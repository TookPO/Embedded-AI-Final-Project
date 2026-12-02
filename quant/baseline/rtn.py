"""Per-output-channel RTN fake quantization for OpenAI CLIP ViT."""

import copy

import torch
from torch import nn

from clip.model import CLIP, ResidualAttentionBlock, Transformer, VisionTransformer
from quant.activation_quant import (
    ActivationQuantizedConv2d,
    ActivationQuantizedLinear,
    CLIPQuantizedAttention,
    MinMaxActivationObserver,
    WeightQuantizationGrid,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)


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
    return WeightQuantizationGrid(
        weight_bits, safe_max / qmax, torch.full_like(safe_max, qmax)
    )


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
        for owner, name in (
            (attention, "in_proj_weight"), (attention.out_proj, "weight"),
            (mlp.c_fc, "weight"), (mlp.c_proj, "weight"),
        ):
            grid = _fake_quantize(getattr(owner, name), 0, weight_bits)
            setattr(owner, name + "_quantization_grid", grid)


def _calibrate_activation_minmax(model, images, tokens, bits, quantize_image, quantize_text):
    if images is None or not isinstance(tokens, torch.Tensor) or tokens.numel() == 0:
        raise ValueError("calibration images and non-empty text tokens are required")
    device = next(model.parameters()).device

    def observer(width):
        return MinMaxActivationObserver(width).to(device)

    def prepare_transformer(transformer):
        for block in transformer.resblocks:
            block.attn = CLIPQuantizedAttention(block.attn)
            for name in (
                "qkv_input_quantizer", "query_quantizer", "key_quantizer",
                "probability_quantizer", "value_quantizer", "projection_input_quantizer",
            ):
                setattr(block.attn, name, observer(bits))
            for name in ("c_fc", "c_proj"):
                setattr(block.mlp, name, ActivationQuantizedLinear(
                    getattr(block.mlp, name), observer(bits), sequence_first=True
                ))

    if quantize_image:
        model.visual.conv1 = ActivationQuantizedConv2d(model.visual.conv1, observer(8))
        prepare_transformer(model.visual.transformer)
        model.visual.projection_input_quantizer = observer(bits)
    if quantize_text:
        prepare_transformer(model.transformer)
        model.text_projection_input_quantizer = observer(bits)

    seen = False
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            for batch in images:
                if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0:
                    raise ValueError("calibration images must contain non-empty image batches")
                model(batch.to(device), tokens.to(device))
                seen = True
    finally:
        for module, training in training_states:
            module.training = training
    if not seen:
        raise ValueError("calibration images must contain at least one batch")

    for path, module in list(model.named_modules()):
        if isinstance(module, MinMaxActivationObserver):
            parent_path, _, name = path.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, name, module.finalize())


def quantize_rtn(
    model, weight_bits=8, quantize_image=True, quantize_text=True, *,
    activation_bits=None, calibration_images=None, calibration_tokens=None,
):
    """Return a deep-copied OpenAI CLIP ViT with selected weights fake-quantized.

    Supports 2-16 bits with symmetric per-output-channel max-absolute min/max
    scaling and round-to-nearest (ties to even). ViT patch convolution, combined
    QKV, attention output and MLP weights, and image/text projections are
    included. Projection matrices use columns as output channels. Biases,
    normalization, embeddings and logit scale remain unchanged.

    If activation_bits is set, calibrated per-tensor min-max fake quantizers
    are applied to both encoders' selected activations; the patch input uses
    8 bits. This does not pack low-bit values, compress storage, or speed up
    inference. ResNet, JIT, and non-OpenAI CLIP architectures are unsupported.
    """
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("quantize_image and quantize_text must be booleans")
    if activation_bits is not None and (
        isinstance(activation_bits, bool) or not isinstance(activation_bits, int)
        or not 2 <= activation_bits <= 16
    ):
        raise ValueError("activation_bits must be None or an integer from 2 through 16")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")

    result = copy.deepcopy(model)
    with torch.no_grad():
        if quantize_image:
            if not isinstance(result.visual.conv1, nn.Conv2d):
                raise ValueError("Expected a CLIP ViT patch convolution")
            result.visual.conv1.weight_quantization_grid = _fake_quantize(
                result.visual.conv1.weight, 0, weight_bits
            )
            _quantize_transformer(result.visual.transformer, weight_bits)
            result.visual.proj_quantization_grid = _fake_quantize(
                result.visual.proj, 1, weight_bits
            )
        if quantize_text:
            _quantize_transformer(result.transformer, weight_bits)
            result.text_projection_quantization_grid = _fake_quantize(
                result.text_projection, 1, weight_bits
            )
    if activation_bits is not None and (quantize_image or quantize_text):
        _calibrate_activation_minmax(
            result, calibration_images, calibration_tokens, activation_bits,
            quantize_image, quantize_text,
        )
        if quantize_image and quantize_text:
            verify_clip_activation_quantization(result, activation_bits)
            verify_clip_weight_quantization(result, weight_bits)
    return result
