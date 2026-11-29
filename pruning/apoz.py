import copy
import math

import torch
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .baseline.l1 import _narrow_linear_input, _narrow_linear_output
from .baseline.taylor import _class_tokens


def _image_batches(images):
    if isinstance(images, torch.Tensor):
        batches = (images,)
    elif images is None:
        raise ValueError("calibration_images are required for image pruning")
    else:
        batches = tuple(images)
    if not batches:
        raise ValueError("calibration_images must contain at least one batch")
    for index, batch in enumerate(batches):
        if (not isinstance(batch, torch.Tensor) or batch.ndim != 4
                or batch.shape[0] == 0 or not batch.is_floating_point()
                or not torch.isfinite(batch).all().item()):
            raise ValueError(
                f"Calibration image batch {index} must be a non-empty finite NCHW tensor"
            )
    return batches


def _mlp_layers(transformer, encoder):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder} encoder must contain CLIP Transformer residual blocks")
    layers = []
    for index, block in enumerate(transformer.resblocks):
        mlp = getattr(block, "mlp", None)
        c_fc = getattr(mlp, "c_fc", None)
        activation = getattr(mlp, "gelu", None)
        c_proj = getattr(mlp, "c_proj", None)
        if not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear):
            raise ValueError(
                f"Unsupported {encoder} residual block {index}: expected linear c_fc and c_proj"
            )
        if not isinstance(activation, nn.Module) or c_fc.out_features != c_proj.in_features:
            raise ValueError(f"Invalid {encoder} MLP dimensions in residual block {index}")
        layers.append((block, activation))
    return layers


def _measure_apoz(model, layers, batches, encoder, batch_size):
    zero_counts = [torch.zeros(block.mlp.c_fc.out_features, dtype=torch.int64) for block, _ in layers]
    total_counts = [0 for _ in layers]
    handles = []

    def make_hook(index):
        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor) or output.ndim < 2:
                raise RuntimeError(f"Unexpected {encoder} MLP activation in block {index}")
            if output.shape[-1] != zero_counts[index].numel():
                raise RuntimeError(f"Unexpected hidden width in {encoder} block {index}")
            reduce_dims = tuple(range(output.ndim - 1))
            zero_counts[index].add_((output.detach() == 0).sum(dim=reduce_dims).cpu())
            total_counts[index] += output.numel() // output.shape[-1]
        return capture

    for index, (_, activation) in enumerate(layers):
        handles.append(activation.register_forward_hook(make_hook(index)))
    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            if encoder == "image":
                for images in batches:
                    for start in range(0, images.shape[0], batch_size):
                        model.encode_image(images[start:start + batch_size].to(device))
            else:
                for tokens in batches:
                    for start in range(0, tokens.shape[0], batch_size):
                        model.encode_text(tokens[start:start + batch_size].to(device))
    finally:
        for handle in handles:
            handle.remove()

    scores = []
    for index, (zeros, total) in enumerate(zip(zero_counts, total_counts)):
        if total == 0:
            raise ValueError(f"No APoZ activations were measured for {encoder} block {index}")
        scores.append(zeros.double() / total)
    return scores


def _prune_transformer(transformer, scores, pruning_ratio, encoder):
    for block_index, (block, apoz) in enumerate(zip(transformer.resblocks, scores)):
        c_fc = block.mlp.c_fc
        c_proj = block.mlp.c_proj
        width = c_fc.out_features
        if apoz.ndim != 1 or apoz.numel() != width or not torch.isfinite(apoz).all().item():
            raise ValueError(f"Invalid APoZ values for {encoder} block {block_index}")
        prune_count = int(width * pruning_ratio)
        if prune_count == 0:
            continue
        if prune_count >= width:
            raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {block_index}")
        if torch.all(apoz == apoz[0]).item():
            raise ValueError(
                f"Exact-zero APoZ cannot rank neurons in {encoder} block {block_index}; "
                "CLIP QuickGELU is generally nonzero. An activation change needs an explicit decision."
            )
        values = apoz.tolist()
        # Higher APoZ neurons are removed; the original index breaks ties deterministically.
        removed = set(sorted(range(width), key=lambda index: (-values[index], index))[:prune_count])
        retained = [index for index in range(width) if index not in removed]
        if not retained:
            raise ValueError(f"APoZ selection empties the {encoder} MLP hidden layer in block {block_index}")
        block.mlp.c_fc = _narrow_linear_output(c_fc, retained)
        block.mlp.c_proj = _narrow_linear_input(c_proj, retained)


def prune_apoz(
    model,
    calibration_images=None,
    class_tokens=None,
    pruning_ratio=0.25,
    prune_image=True,
    prune_text=True,
    batch_size=32,
):
    # Prune high exact-zero APoZ MLP neurons using validation images and class prompts.
    # QuickGELU has no ReLU-style zero region, so tied exact-zero scores are rejected.
    # Fixed-ratio channel removal omits the paper's iterative thresholding and retraining.
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not math.isfinite(pruning_ratio) or not 0 <= pruning_ratio < 1:
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("APoZ pruning requires the CLIP model to reside on one device")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    image_batches = _image_batches(calibration_images) if prune_image else ()
    tokens = _class_tokens(class_tokens, model) if prune_text else None
    result = copy.deepcopy(model)
    training_states = [(module, module.training) for module in result.modules()]
    try:
        result.eval()
        if prune_image:
            image_layers = _mlp_layers(result.visual.transformer, "image")
            image_scores = _measure_apoz(
                result, image_layers, image_batches, "image", batch_size
            )
        else:
            image_scores = None
        if prune_text:
            text_layers = _mlp_layers(result.transformer, "text")
            text_scores = _measure_apoz(
                result, text_layers, (tokens,), "text", batch_size
            )
        else:
            text_scores = None
    finally:
        for module, training in reversed(training_states):
            module.training = training

    if prune_image:
        _prune_transformer(result.visual.transformer, image_scores, pruning_ratio, "image")
    if prune_text:
        _prune_transformer(result.transformer, text_scores, pruning_ratio, "text")
    return result
