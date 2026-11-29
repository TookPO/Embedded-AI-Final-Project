"""ThiNet-style next-layer reconstruction pruning for OpenAI CLIP ViT."""

import copy
import math

import torch
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .l1 import _narrow_linear_input, _narrow_linear_output
from .taylor import _class_tokens


def _batches(data, name, dimensions):
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError(f"{name} are required")
    else:
        batches = tuple(data)
    if not batches:
        raise ValueError(f"{name} must contain at least one batch")
    for index, batch in enumerate(batches):
        if not isinstance(batch, torch.Tensor) or batch.ndim != dimensions or batch.shape[0] == 0:
            shape = "NCHW" if dimensions == 4 else "batch-by-context"
            raise ValueError(f"{name} batch {index} must be a non-empty {shape} tensor")
        if dimensions == 4 and (not batch.is_floating_point() or not torch.isfinite(batch).all().item()):
            raise ValueError(f"{name} batch {index} must contain finite floating-point values")
    return batches


def _transformer_layers(transformer, encoder):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder} encoder must contain CLIP Transformer residual blocks")
    layers = []
    for index, block in enumerate(transformer.resblocks):
        mlp = getattr(block, "mlp", None)
        c_fc = getattr(mlp, "c_fc", None)
        gelu = getattr(mlp, "gelu", None)
        c_proj = getattr(mlp, "c_proj", None)
        if not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear) or not isinstance(gelu, nn.Module):
            raise ValueError(f"Unsupported {encoder} residual block {index}: expected c_fc, gelu, and c_proj")
        if c_fc.out_features != c_proj.in_features:
            raise ValueError(f"Invalid {encoder} residual block {index}: c_fc/c_proj widths differ")
        if c_fc.out_features < 1:
            raise ValueError(f"{encoder} residual block {index} has an empty MLP hidden layer")
        layers.append(gelu)
    return layers


def _sample_activations(model, batches, modules, max_samples, seed, encoder):
    if max_samples < len(batches):
        raise ValueError(
            "max_feature_samples must be at least the number of calibration batches "
            "so each batch contributes activation samples"
        )

    layer_samples = [[] for _ in modules]
    quotas = [max_samples // len(batches) + (index < max_samples % len(batches))
              for index in range(len(batches))]
    handles = []

    def make_hook(layer_index):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + layer_index)

        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor) or output.ndim < 2:
                raise RuntimeError(f"Unexpected MLP activation tensor in layer {layer_index}")
            features = output.detach().reshape(-1, output.shape[-1])
            quota = quotas[current_batch[0]]
            if quota < features.shape[0]:
                indices = torch.randperm(features.shape[0], generator=generator)[:quota]
                features = features.index_select(0, indices.to(features.device))
            layer_samples[layer_index].append(features.float().cpu())
        return capture

    current_batch = [0]
    for layer_index, module in enumerate(modules):
        handles.append(module.register_forward_hook(make_hook(layer_index)))
    device = next(model.parameters()).device
    dtype = model.dtype
    try:
        with torch.no_grad():
            for batch_index, batch in enumerate(batches):
                current_batch[0] = batch_index
                if encoder == "image":
                    model.encode_image(batch.to(device=device, dtype=dtype))
                else:
                    model.encode_text(batch.to(device=device))
    finally:
        for handle in handles:
            handle.remove()
    if any(not samples for samples in layer_samples):
        raise RuntimeError("Failed to collect calibration activations for every MLP layer")
    return [torch.cat(samples, dim=0) for samples in layer_samples]


def _greedy_removed_channels(gram, count):
    width = gram.shape[0]
    if gram.ndim != 2 or gram.shape[1] != width or not torch.isfinite(gram).all().item():
        raise ValueError("ThiNet channel Gram matrix must be finite and square")
    if count < 0 or count >= width:
        raise ValueError("ThiNet must retain at least one MLP hidden channel")

    gram = (gram + gram.t()) * 0.5
    channel_norms = gram.diagonal()
    accumulated_cross_terms = torch.zeros(width, dtype=gram.dtype)
    removed = []
    available = torch.ones(width, dtype=torch.bool)
    for _ in range(count):
        objective_delta = channel_norms + 2.0 * accumulated_cross_terms
        objective_delta[~available] = torch.inf
        # torch.argmin returns the first index on ties.
        index = int(objective_delta.argmin().item())
        removed.append(index)
        available[index] = False
        accumulated_cross_terms += gram[:, index]
    return removed


def _prune_transformer(transformer, sampled_activations, pruning_ratio, encoder):
    for block_index, (block, activations) in enumerate(zip(transformer.resblocks, sampled_activations)):
        c_fc = block.mlp.c_fc
        c_proj = block.mlp.c_proj
        width = c_fc.out_features
        prune_count = int(width * pruning_ratio)
        if prune_count == 0:
            continue
        if prune_count >= width:
            raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {block_index}")
        if activations.ndim != 2 or activations.shape[1] != width:
            raise ValueError(f"Invalid calibration activation width for {encoder} block {block_index}")

        # ThiNet's Eq. (6): minimize ||sum_{c in T} xhat_c||^2 for the
        # removed-channel set T, where xhat_c = activation_c * c_proj[:, c].
        activation_gram = activations.double().t().matmul(activations.double())
        weight = c_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        weight_gram = weight.t().matmul(weight)
        contribution_gram = activation_gram * weight_gram
        removed = set(_greedy_removed_channels(contribution_gram, prune_count))
        retained = [index for index in range(width) if index not in removed]
        if not retained:
            raise ValueError(f"ThiNet selection leaves an empty {encoder} MLP hidden layer in block {block_index}")
        block.mlp.c_fc = _narrow_linear_output(c_fc, retained)
        block.mlp.c_proj = _narrow_linear_input(c_proj, retained)


def prune_thinet(
    model,
    calibration_images,
    class_tokens,
    pruning_ratio,
    prune_image=True,
    prune_text=True,
    max_feature_samples=512,
    sample_seed=42,
):
    """Return a copied CLIP ViT with ThiNet-style structured MLP pruning.

    The selector follows Luo et al., ``ThiNet: A Filter Level Pruning Method
    for Deep Neural Network Compression`` (ICCV 2017), section 3.2 and Eq. 6.
    For each hidden channel c, a calibration activation row A[:, c] and the
    corresponding next-layer projection column W[:, c] define its contribution
    xhat_c = A[:, c] * W[:, c]. The selected removed set T greedily minimizes
    ThiNet's next-layer reconstruction objective ||sum(c in T, xhat_c)||^2.
    The implementation computes the exact channel Gram matrix
    (A.T @ A) * (W.T @ W), then adds the candidate with the smallest objective
    increase one at a time. ``pruning_ratio`` is the fraction removed, matching
    the L1/Taylor helpers; ``int(hidden_width * ratio)`` channels are removed.

    Pass preprocessed validation/calibration image batches when pruning the
    image encoder, and ordered CLIP class prompt tokens when pruning the text
    encoder. Image MLP activations are sampled from those images; text MLP
    activations are sampled from the class prompts used by zero-shot inference.
    A fixed seed samples at most ``max_feature_samples`` activation rows per
    block, apportioned across batches. No train/test images, labels, optimizer,
    or fine-tuning are used.

    This CLIP ViT adaptation uses post-GELU MLP hidden channels in place of CNN
    filters, and c_proj's pre-residual output contribution in place of the next
    convolution output. To avoid a full feature-matrix cache, per-layer
    activations are collected from one forward pass of the unpruned model and
    all MLP blocks are then pruned from those statistics. The paper's original
    CNN experiments prune layerwise and fine-tune; neither step is reproduced
    here. This helper makes no claim of reproducing the paper's benchmark
    results.
    """
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if pruning_ratio < 0 or pruning_ratio >= 1 or not math.isfinite(pruning_ratio):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if isinstance(max_feature_samples, bool) or not isinstance(max_feature_samples, int) or max_feature_samples < 1:
        raise ValueError("max_feature_samples must be a positive integer")
    if isinstance(sample_seed, bool) or not isinstance(sample_seed, int):
        raise ValueError("sample_seed must be an integer")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    image_batches = _batches(calibration_images, "calibration_images", 4) if prune_image else ()
    tokens = _class_tokens(class_tokens, model) if prune_text else None
    text_batches = _batches(tokens, "class_tokens", 2) if prune_text else ()
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("ThiNet pruning requires the CLIP model to reside on one device")

    result = copy.deepcopy(model)
    if prune_image:
        image_modules = _transformer_layers(result.visual.transformer, "image")
        image_activations = _sample_activations(
            result, image_batches, image_modules, max_feature_samples, sample_seed, "image"
        )
        _prune_transformer(result.visual.transformer, image_activations, pruning_ratio, "image")
    if prune_text:
        text_modules = _transformer_layers(result.transformer, "text")
        text_activations = _sample_activations(
            result, text_batches, text_modules, max_feature_samples, sample_seed, "text"
        )
        _prune_transformer(result.transformer, text_activations, pruning_ratio, "text")
    return result
