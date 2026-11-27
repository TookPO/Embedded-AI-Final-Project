"""Weight-only per-output-channel RTN fake quantization for OpenAI CLIP ViT."""

import copy

import torch
from torch import nn

from clip.model import CLIP, ResidualAttentionBlock, Transformer, VisionTransformer


def _fake_quantize(weight, output_axis, weight_bits):
    if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
        raise ValueError("Expected a floating-point weight parameter")
    if weight.ndim < 2 or weight.numel() == 0:
        raise ValueError("Expected a non-empty weight tensor with at least two dimensions")

    working_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    values = weight.detach().to(dtype=working_dtype)
    if not torch.isfinite(values).all().item():
        raise ValueError("Weights must contain only finite values")

    reduce_axes = tuple(axis for axis in range(values.ndim) if axis != output_axis)
    max_abs = values.abs().amax(dim=reduce_axes, keepdim=True)
    safe_max = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)
    qmax = (1 << (weight_bits - 1)) - 1
    rounded = (values / safe_max * qmax).round().clamp(-qmax, qmax)
    weight.copy_((rounded / qmax * max_abs).to(dtype=weight.dtype))


def _quantize_transformer(transformer, weight_bits):
    if not isinstance(transformer, Transformer) or not getattr(transformer, "resblocks", None):
        raise ValueError("Expected an OpenAI CLIP transformer with residual blocks")
    for block in transformer.resblocks:
        if not isinstance(block, ResidualAttentionBlock) or not isinstance(getattr(block, "attn", None), nn.MultiheadAttention):
            raise ValueError("Unsupported CLIP attention block")
        attention = block.attn
        if attention.in_proj_weight is None or not isinstance(attention.out_proj, nn.Linear):
            raise ValueError("Expected combined QKV and linear attention output weights")
        mlp = getattr(block, "mlp", None)
        if not isinstance(getattr(mlp, "c_fc", None), nn.Linear) or not isinstance(getattr(mlp, "c_proj", None), nn.Linear):
            raise ValueError("Expected CLIP linear MLP layers")
        for weight in (
            attention.in_proj_weight, attention.out_proj.weight,
            mlp.c_fc.weight, mlp.c_proj.weight,
        ):
            _fake_quantize(weight, 0, weight_bits)


def quantize_rtn(model, weight_bits=8, quantize_image=True, quantize_text=True):
    """Return a deep-copied OpenAI CLIP ViT with selected weights fake-quantized.

    Supports 2-16 bits with symmetric per-output-channel max-absolute min/max
    scaling and round-to-nearest (ties to even). ViT patch convolution, combined
    QKV, attention output and MLP weights, and image/text projections are
    included. Projection matrices use columns as output channels. Biases,
    normalization, embeddings and logit scale remain unchanged.

    Both encoder switches may be False to obtain an unchanged copy. This does
    not calibrate activations, pack low-bit weights, compress storage, or speed
    up inference. ResNet, JIT, and non-OpenAI CLIP architectures are unsupported.
    """
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("quantize_image and quantize_text must be booleans")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")

    result = copy.deepcopy(model)
    with torch.no_grad():
        if quantize_image:
            if not isinstance(result.visual.conv1, nn.Conv2d):
                raise ValueError("Expected a CLIP ViT patch convolution")
            _fake_quantize(result.visual.conv1.weight, 0, weight_bits)
            _quantize_transformer(result.visual.transformer, weight_bits)
            _fake_quantize(result.visual.proj, 1, weight_bits)
        if quantize_text:
            _quantize_transformer(result.transformer, weight_bits)
            _fake_quantize(result.text_projection, 1, weight_bits)
    return result
