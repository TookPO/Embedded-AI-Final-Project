"""L1-magnitude structured neuron pruning for OpenAI CLIP ViT MLPs."""

import copy
import math

import torch
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from quant.activation_quant import ActivationQuantizedLinear, WeightQuantizationGrid


def _preserve_quantized_linear(source, narrowed, output_index=None):
    if isinstance(source, ActivationQuantizedLinear):
        narrowed = ActivationQuantizedLinear(
            narrowed, copy.deepcopy(source.input_quantizer),
            sequence_first=source.sequence_first,
        )
    grid = getattr(source, "weight_quantization_grid", None)
    if grid is not None:
        if not isinstance(grid, WeightQuantizationGrid):
            raise TypeError("Unsupported weight quantization grid")
        scale, zero_point = grid.scale, grid.zero_point
        if output_index is not None:
            scale = scale.index_select(0, output_index)
            zero_point = zero_point.index_select(0, output_index)
        narrowed.weight_quantization_grid = WeightQuantizationGrid(grid.bits, scale, zero_point)
    return narrowed


def _narrow_linear_output(layer, indices):
    narrowed = nn.Linear(
        layer.in_features,
        len(indices),
        bias=layer.bias is not None,
        device=layer.weight.device,
        dtype=layer.weight.dtype,
    )
    index = torch.tensor(indices, device=layer.weight.device, dtype=torch.long)
    with torch.no_grad():
        narrowed.weight.copy_(layer.weight.index_select(0, index))
        if layer.bias is not None:
            narrowed.bias.copy_(layer.bias.index_select(0, index))
    narrowed.weight.requires_grad_(layer.weight.requires_grad)
    if layer.bias is not None:
        narrowed.bias.requires_grad_(layer.bias.requires_grad)
    narrowed.train(layer.training)
    return _preserve_quantized_linear(layer, narrowed, output_index=index)


def _narrow_linear_input(layer, indices):
    narrowed = nn.Linear(
        len(indices),
        layer.out_features,
        bias=layer.bias is not None,
        device=layer.weight.device,
        dtype=layer.weight.dtype,
    )
    index = torch.tensor(indices, device=layer.weight.device, dtype=torch.long)
    with torch.no_grad():
        narrowed.weight.copy_(layer.weight.index_select(1, index))
        if layer.bias is not None:
            narrowed.bias.copy_(layer.bias)
    narrowed.weight.requires_grad_(layer.weight.requires_grad)
    if layer.bias is not None:
        narrowed.bias.requires_grad_(layer.bias.requires_grad)
    narrowed.train(layer.training)
    return _preserve_quantized_linear(layer, narrowed)


def _prune_transformer(transformer, pruning_ratio, encoder_name):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder_name} encoder must contain CLIP Transformer residual blocks")

    for block_index, block in enumerate(transformer.resblocks):
        mlp = getattr(block, "mlp", None)
        c_fc = getattr(mlp, "c_fc", None)
        c_proj = getattr(mlp, "c_proj", None)
        if not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear):
            raise ValueError(
                f"Unsupported {encoder_name} residual block {block_index}: "
                "expected linear mlp.c_fc and mlp.c_proj layers"
            )
        if c_fc.out_features != c_proj.in_features:
            raise ValueError(
                f"Invalid {encoder_name} residual block {block_index}: "
                "c_fc output width must match c_proj input width"
            )
        if c_fc.out_features < 1:
            raise ValueError(f"{encoder_name} residual block {block_index} has an empty MLP hidden layer")

        prune_count = int(c_fc.out_features * pruning_ratio)
        if prune_count == 0:
            continue
        if prune_count >= c_fc.out_features:
            raise ValueError(
                f"Pruning ratio removes every hidden neuron in {encoder_name} "
                f"residual block {block_index}"
            )

        scores = c_fc.weight.detach().abs().sum(dim=1).cpu().tolist()
        # Index is the tie-breaker, so equal-magnitude neurons are selected deterministically.
        pruned = set(sorted(range(len(scores)), key=lambda index: (scores[index], index))[:prune_count])
        retained = [index for index in range(len(scores)) if index not in pruned]
        if not retained:
            raise ValueError(
                f"Pruning ratio leaves an empty hidden layer in {encoder_name} "
                f"residual block {block_index}"
            )
        block.mlp.c_fc = _narrow_linear_output(c_fc, retained)
        block.mlp.c_proj = _narrow_linear_input(c_proj, retained)


def prune_l1(model, pruning_ratio, prune_image=True, prune_text=True):
    """Return a copied CLIP ViT with L1-pruned MLP hidden neurons.

    For each selected encoder, every MLP neuron's score is the L1 norm of its
    ``c_fc`` weight row (bias is not included). The lowest-scoring
    ``int(hidden_width * pruning_ratio)`` neurons are removed from ``c_fc``
    output rows and bias entries, and the matching ``c_proj`` input columns.
    Residual and embedding widths are unchanged. Equal scores are broken by
    original neuron index. A ratio of zero returns an unmodified deep copy.

    Only non-JIT OpenAI CLIP models with ViT image encoders are supported.
    Image and text encoders can be pruned independently. The source model is
    never modified; retained parameters preserve device, dtype, trainability,
    and layer training state. This is a structured MLP-neuron pruning
    baseline, not a claim of reproducing a CLIP result from the CNN L1 filter
    pruning literature.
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

    result = copy.deepcopy(model)
    if prune_image:
        _prune_transformer(result.visual.transformer, pruning_ratio, "image")
    if prune_text:
        _prune_transformer(result.transformer, pruning_ratio, "text")
    return result
