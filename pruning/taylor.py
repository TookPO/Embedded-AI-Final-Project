"""First-order Taylor structured neuron pruning for OpenAI CLIP ViT."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .l1 import _narrow_linear_input, _narrow_linear_output


def _calibration_batches(images, labels):
    if isinstance(images, torch.Tensor):
        image_batches = (images,)
    elif images is None:
        raise ValueError("calibration_images are required")
    else:
        image_batches = tuple(images)

    if isinstance(labels, torch.Tensor):
        label_batches = (labels,)
    elif labels is None:
        raise ValueError("calibration_labels are required")
    else:
        label_batches = tuple(labels)

    if not image_batches or len(image_batches) != len(label_batches):
        raise ValueError("Calibration images and labels must contain the same non-zero number of batches")
    batches = []
    for index, (image_batch, label_batch) in enumerate(zip(image_batches, label_batches)):
        if not isinstance(image_batch, torch.Tensor) or image_batch.ndim != 4 or image_batch.shape[0] == 0:
            raise ValueError(f"Calibration image batch {index} must be a non-empty NCHW tensor")
        if not image_batch.is_floating_point() or not torch.isfinite(image_batch).all().item():
            raise ValueError(f"Calibration image batch {index} must contain finite floating-point values")
        if not isinstance(label_batch, torch.Tensor) or label_batch.ndim != 1 or label_batch.shape[0] != image_batch.shape[0]:
            raise ValueError(f"Calibration label batch {index} must contain one label per image")
        if label_batch.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Calibration label batch {index} must contain integer class indices")
        batches.append((image_batch, label_batch))
    return tuple(batches)


def _class_tokens(tokens, model):
    if isinstance(tokens, torch.Tensor):
        batches = (tokens,)
    elif tokens is None:
        raise ValueError("class_tokens are required for zero-shot Taylor calibration")
    else:
        batches = tuple(tokens)
    if not batches or any(not isinstance(batch, torch.Tensor) or batch.ndim != 2 for batch in batches):
        raise ValueError("class_tokens must contain non-empty batches of token sequences")
    tokens = torch.cat(batches, dim=0)
    if tokens.shape[0] == 0 or tokens.shape[1] != model.context_length:
        raise ValueError(f"class_tokens must have shape [classes, {model.context_length}]")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("class_tokens must contain integer token IDs")
    if (tokens < 0).any().item() or (tokens >= model.vocab_size).any().item():
        raise ValueError("class_tokens contain IDs outside the CLIP vocabulary")
    return tokens


def _transformer_gelu_layers(transformer, encoder):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder} encoder must contain CLIP Transformer residual blocks")
    layers = []
    for block_index, block in enumerate(transformer.resblocks):
        mlp = getattr(block, "mlp", None)
        c_fc = getattr(mlp, "c_fc", None)
        gelu = getattr(mlp, "gelu", None)
        c_proj = getattr(mlp, "c_proj", None)
        if not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear) or not isinstance(gelu, nn.Module):
            raise ValueError(f"Unsupported {encoder} residual block {block_index}: expected c_fc, gelu, and c_proj")
        if c_fc.out_features != c_proj.in_features:
            raise ValueError(f"Invalid {encoder} residual block {block_index}: c_fc/c_proj widths differ")
        if c_fc.out_features < 1:
            raise ValueError(f"{encoder} residual block {block_index} has an empty MLP hidden layer")
        layers.append(gelu)
    return layers


def _collect_taylor_scores(model, batches, class_tokens, encoder, gelu_layers):
    blocks = model.visual.transformer.resblocks if encoder == "image" else model.transformer.resblocks
    scores = [torch.zeros(block.mlp.c_fc.out_features, dtype=torch.float64) for block in blocks]
    activations = [[] for _ in gelu_layers]
    handles = []

    def make_hook(index):
        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                raise RuntimeError(f"Taylor activation for {encoder} block {index} is not differentiable")
            output.retain_grad()
            activations[index].append(output)
        return capture

    for index, layer in enumerate(gelu_layers):
        handles.append(layer.register_forward_hook(make_hook(index)))
    embedding_handle = None
    if encoder == "text":
        def enable_embedding_gradient(_module, _inputs, output):
            return output.detach().requires_grad_(True)
        embedding_handle = model.token_embedding.register_forward_hook(enable_embedding_gradient)

    device = next(model.parameters()).device
    dtype = model.dtype
    samples = 0
    try:
        with torch.enable_grad():
            for image_batch, label_batch in batches:
                activations = [[] for _ in gelu_layers]
                images = image_batch.to(device=device, dtype=dtype)
                labels = label_batch.to(device=device, dtype=torch.long)
                if encoder == "image":
                    with torch.no_grad():
                        text_features = model.encode_text(class_tokens.to(device))
                        text_features = F.normalize(text_features.float(), dim=-1)
                    images = images.detach().requires_grad_(True)
                    image_features = F.normalize(model.encode_image(images).float(), dim=-1)
                    logits = model.logit_scale.exp().float() * image_features @ text_features.t()
                else:
                    with torch.no_grad():
                        image_features = F.normalize(model.encode_image(images).float(), dim=-1)
                    text_features = F.normalize(model.encode_text(class_tokens.to(device)).float(), dim=-1)
                    logits = model.logit_scale.exp().float() * image_features @ text_features.t()
                if labels.numel() and (labels.min().item() < 0 or labels.max().item() >= class_tokens.shape[0]):
                    raise ValueError("Calibration labels must index the supplied class_tokens")
                loss = F.cross_entropy(logits, labels)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"Non-finite zero-shot calibration loss for {encoder} encoder")
                loss.backward()
                if any(not values for values in activations):
                    raise RuntimeError(f"Did not capture all {encoder} MLP activations")
                for index, values in enumerate(activations):
                    contribution = torch.zeros_like(scores[index])
                    for activation in values:
                        if activation.grad is None:
                            raise RuntimeError(f"Missing Taylor gradient for {encoder} block {index}")
                        reduce_dims = tuple(range(activation.ndim - 1))
                        contribution += (activation.detach() * activation.grad.detach()).abs().sum(
                            dim=reduce_dims
                        ).to(device="cpu", dtype=torch.float64)
                    scores[index] += contribution * labels.numel()
                samples += labels.numel()
                model.zero_grad(set_to_none=True)
                del images, labels, logits, loss
    finally:
        for handle in handles:
            handle.remove()
        if embedding_handle is not None:
            embedding_handle.remove()
        model.zero_grad(set_to_none=True)

    if samples == 0:
        raise ValueError("Taylor calibration requires at least one labeled image")
    return [score / samples for score in scores]


def _apply_taylor_scores(transformer, scores, pruning_ratio, encoder):
    for block_index, (block, score) in enumerate(zip(transformer.resblocks, scores)):
        c_fc = block.mlp.c_fc
        c_proj = block.mlp.c_proj
        if score.ndim != 1 or score.numel() != c_fc.out_features or not torch.isfinite(score).all().item():
            raise ValueError(f"Invalid Taylor importance scores for {encoder} residual block {block_index}")
        prune_count = int(c_fc.out_features * pruning_ratio)
        if prune_count == 0:
            continue
        if prune_count >= c_fc.out_features:
            raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {block_index}")
        values = score.tolist()
        pruned = set(sorted(range(len(values)), key=lambda index: (values[index], index))[:prune_count])
        retained = [index for index in range(len(values)) if index not in pruned]
        if not retained:
            raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {block_index}")
        block.mlp.c_fc = _narrow_linear_output(c_fc, retained)
        block.mlp.c_proj = _narrow_linear_input(c_proj, retained)


def prune_taylor(
    model,
    calibration_images,
    calibration_labels,
    class_tokens,
    pruning_ratio,
    prune_image=True,
    prune_text=True,
):
    """Return a copied CLIP ViT with first-order Taylor-pruned MLP neurons.

    Importance for each hidden neuron is the calibration-set sum of
    ``abs(activation * d(loss)/d(activation))``, averaged per calibration image
    and reduced over sequence positions. ``loss`` is zero-shot
    cross-entropy between the supplied image batches and their integer class
    labels, using the supplied ordered CLIP class-prompt tokens. Image and text
    encoder scores are measured independently on the same untouched model copy.

    Pass preprocessed validation/calibration images, their labels, and all
    candidate class prompt tokens. No training split, evaluation/test samples,
    optimizer, or parameter update is used. The caller is responsible for
    supplying calibration-only data. For each selected encoder, the lowest
    ``int(hidden_width * pruning_ratio)`` scores are removed from ``c_fc``
    output rows and bias entries and the corresponding ``c_proj`` input
    columns. Residual and embedding dimensions remain unchanged; tied scores
    are broken by original neuron index.

    Only non-JIT OpenAI CLIP models with ViT image encoders are supported.
    The source model is not modified; retained parameters preserve device,
    dtype, trainability, and module mode. This is structured MLP neuron
    pruning based on a first-order Taylor approximation, not retraining.
    """
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if pruning_ratio < 0 or pruning_ratio >= 1 or not math.isfinite(pruning_ratio):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    batches = _calibration_batches(calibration_images, calibration_labels)
    tokens = _class_tokens(class_tokens, model)
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("Taylor pruning requires the CLIP model to reside on one device")
    for _, labels in batches:
        if labels.numel() and (
            labels.min().item() < 0 or labels.max().item() >= tokens.shape[0]
        ):
            raise ValueError("Calibration labels must index the supplied class_tokens")

    result = copy.deepcopy(model)
    image_layers = _transformer_gelu_layers(result.visual.transformer, "image") if prune_image else None
    text_layers = _transformer_gelu_layers(result.transformer, "text") if prune_text else None
    training_states = [(module, module.training) for module in result.modules()]
    gradient_states = [(parameter, parameter.requires_grad) for parameter in result.parameters()]
    try:
        result.eval()
        for parameter, _ in gradient_states:
            parameter.requires_grad_(False)
        image_scores = (
            _collect_taylor_scores(result, batches, tokens, "image", image_layers)
            if prune_image else None
        )
        text_scores = (
            _collect_taylor_scores(result, batches, tokens, "text", text_layers)
            if prune_text else None
        )
    finally:
        for parameter, requires_grad in gradient_states:
            parameter.requires_grad_(requires_grad)
        for module, training in reversed(training_states):
            module.training = training

    if prune_image:
        _apply_taylor_scores(result.visual.transformer, image_scores, pruning_ratio, "image")
    if prune_text:
        _apply_taylor_scores(result.transformer, text_scores, pruning_ratio, "text")
    return result
