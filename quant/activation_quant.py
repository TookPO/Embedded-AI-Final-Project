"""Reusable affine fake-quantization primitives for calibrated activations."""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


@contextmanager
def temporary_reference_image_encoder(model, reference):
    """Temporarily use the reference image parameters without activation quantization."""
    current = dict(model.named_parameters())
    source = {
        name: parameter for name, parameter in reference.named_parameters()
        if name.startswith("visual.")
    }
    if not source or any(name not in current or current[name].shape != value.shape
                         for name, value in source.items()):
        raise ValueError("Reference image encoder parameters do not match")
    saved = {name: current[name].detach().cpu().clone() for name in source}
    quantizers = [
        (module, module.enabled)
        for module in model.visual.modules() if isinstance(module, AffineActivationQuantizer)
    ]
    try:
        with torch.no_grad():
            for name, value in source.items():
                current[name].copy_(value)
        for quantizer, _ in quantizers:
            quantizer.enabled = False
        yield
    finally:
        with torch.no_grad():
            for name, value in saved.items():
                current[name].copy_(value)
        for quantizer, enabled in quantizers:
            quantizer.enabled = enabled


def minmax_activation_parameters(values, bits):
    """Return per-tensor affine parameters for a min-max baseline."""
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
        raise ValueError("activation bits must be an integer from 2 through 16")
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("calibration activations must be a floating-point tensor")
    if values.numel() == 0:
        raise ValueError("calibration activations must not be empty")
    values = values.detach().float()
    if not torch.isfinite(values).all().item():
        raise ValueError("calibration activations must be finite")
    zero = values.new_zeros(())
    minimum = torch.minimum(values.amin(), zero)
    maximum = torch.maximum(values.amax(), zero)
    return _minmax_parameters_from_bounds(minimum, maximum, bits)


def _minmax_parameters_from_bounds(minimum, maximum, bits):
    levels = (1 << bits) - 1
    scale = (maximum - minimum) / levels
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    if not torch.isfinite(scale).all().item():
        raise ValueError("Min-max activation scale is non-finite")
    zero_point = (-minimum / scale).round().clamp(0, levels)
    return scale, zero_point


@torch.no_grad()
def search_channelwise_activation_parameters(values, bits, *, candidates=128, channel_chunk=8):
    """Search the FIMA-Q channel-wise input-MSE candidates for reparameterization.

    https://github.com/ShiheWang/FIMA-Q/blob/main/quant_layers/linear.py
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
        raise ValueError("activation bits must be an integer from 2 through 16")
    zero_point_count = min(16, 1 << bits)
    if (isinstance(candidates, bool) or not isinstance(candidates, int)
            or candidates < zero_point_count or candidates % zero_point_count):
        raise ValueError("candidates must be a positive multiple of the zero-point count")
    if isinstance(channel_chunk, bool) or not isinstance(channel_chunk, int) or channel_chunk < 1:
        raise ValueError("channel_chunk must be a positive integer")
    if not isinstance(values, torch.Tensor) or not values.is_floating_point() or values.ndim < 2:
        raise ValueError("Expected floating-point activation samples with a feature dimension")
    if values.numel() == 0:
        raise ValueError("Activation samples must not be empty")
    flattened = values.detach().float().reshape(-1, values.shape[-1])
    if not torch.isfinite(flattened).all().item():
        raise ValueError("Activation samples must be finite")
    levels = (1 << bits) - 1
    scale_count = candidates // zero_point_count
    split = torch.linspace(0, 1, scale_count, device=values.device)
    first_zero = (1 << (bits - 1)) - zero_point_count // 2
    zeros = torch.arange(first_zero, first_zero + zero_point_count, device=values.device)
    zeros = zeros.repeat_interleave(scale_count).float().view(1, -1)
    scale_results, zero_results = [], []
    for start in range(0, flattened.shape[1], channel_chunk):
        sample = flattened[:, start:start + channel_chunk]
        if sample.numel() > (1 << 24):
            raise ValueError("Calibration channel chunk exceeds torch.quantile's input limit")
        pct = torch.tensor([0.9, 1.0], device=sample.device)
        uppers = torch.quantile(sample, pct, dim=0)
        lowers = torch.quantile(sample, 1 - pct, dim=0)
        narrow = uppers[0] - lowers[0]
        full = uppers[1] - lowers[1]
        scales = ((narrow[:, None] + (full - narrow)[:, None] * split) / levels)
        scales = scales.clamp(min=1e-4).repeat(1, zero_point_count)
        quantized = (sample.unsqueeze(-1) / scales.unsqueeze(0)).round()
        quantized = (quantized + zeros).clamp(0, levels)
        reconstructed = (quantized - zeros) * scales.unsqueeze(0)
        similarity = -(sample.unsqueeze(-1) - reconstructed).square().mean(dim=0)
        best = similarity.topk(k=1, dim=-1).indices
        scale_results.append(scales.gather(-1, best).squeeze(-1))
        zero_results.append(zeros.expand(sample.shape[-1], -1).gather(-1, best).squeeze(-1))
    return torch.cat(scale_results), torch.cat(zero_results)


@torch.no_grad()
def search_linear_quantization_parameters(
    inputs, weight, bias, weight_bits, activation_bits, *, token_wise,
    candidates=128, search_rounds=3, batch_size=32, candidate_batch_size=4,
    fixed_weight=False,
):
    """Search released affine weight/input grids using linear output MSE."""
    for name, bits in (("weight_bits", weight_bits), ("activation_bits", activation_bits)):
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
            raise ValueError(f"{name} must be an integer from 2 through 16")
    for name, value in (("candidates", candidates), ("search_rounds", search_rounds),
                        ("batch_size", batch_size), ("candidate_batch_size", candidate_batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(token_wise, bool):
        raise ValueError("token_wise must be a boolean")
    if not isinstance(fixed_weight, bool):
        raise ValueError("fixed_weight must be a boolean")
    if (not isinstance(inputs, torch.Tensor) or not isinstance(weight, torch.Tensor)
            or not inputs.is_floating_point() or not weight.is_floating_point()
            or inputs.ndim not in (2, 3) or weight.ndim != 2 or inputs.numel() == 0
            or weight.numel() == 0 or inputs.shape[-1] != weight.shape[-1]
            or inputs.device != weight.device):
        raise ValueError("Expected compatible non-empty batch-first linear inputs and weights")
    if bias is not None and (not isinstance(bias, torch.Tensor)
                             or bias.shape != weight.shape[:1] or bias.device != weight.device):
        raise ValueError("Invalid linear bias")
    inputs, weight = inputs.detach().float(), weight.detach().float()
    bias = None if bias is None else bias.detach().float()
    if any(not torch.isfinite(value).all().item() for value in (inputs, weight)):
        raise ValueError("Linear calibration inputs and weights must be finite")
    if bias is not None and not torch.isfinite(bias).all().item():
        raise ValueError("Linear bias must be finite")
    device = inputs.device

    def candidate_grid(narrow, full, bits, *, kind, minimum_scale=None):
        zero_count = min(16, 1 << bits)
        if candidates % zero_count:
            raise ValueError("candidates must be divisible by the number of zero points")
        scale_count = candidates // zero_count
        if scale_count < 1:
            raise ValueError("Too few candidates")
        steps = torch.linspace(0, 1, scale_count, device=device)
        scales = (narrow[..., None] + (full - narrow)[..., None] * steps) / ((1 << bits) - 1)
        if minimum_scale is not None:
            scales = scales.clamp(min=minimum_scale)
        if not torch.isfinite(scales).all().item() or (scales <= 0).any().item():
            raise ValueError(
                f"Linear {kind} percentile candidates produced invalid scales "
                f"(nonfinite={(~torch.isfinite(scales)).sum().item()}, "
                f"zero={(scales == 0).sum().item()}, negative={(scales < 0).sum().item()}, "
                f"zero_narrow_ranges={(narrow == 0).sum().item()}, "
                f"zero_full_ranges={(full == 0).sum().item()})"
            )
        scales = scales.repeat(*([1] * narrow.ndim), zero_count)
        first_zero = (1 << (bits - 1)) - zero_count // 2
        zeros = torch.arange(first_zero, first_zero + zero_count, device=device)
        zeros = zeros.repeat_interleave(scale_count).float()
        return scales, zeros.expand_as(scales)

    pct = torch.tensor([0.9, 1.0], device=device)
    if not fixed_weight:
        if weight.numel() > (1 << 24):
            raise ValueError("Linear weights exceed torch.quantile's input limit")
        w_upper = torch.quantile(weight, pct, dim=-1)
        w_lower = torch.quantile(weight, 1 - pct, dim=-1)
        weight_scales, weight_zeros = candidate_grid(
            w_upper[0] - w_lower[0], w_upper[1] - w_lower[1], weight_bits, kind="weight"
        )
        weight_scales = weight_scales.transpose(0, 1)
        weight_zeros = weight_zeros.transpose(0, 1)

    groups = 1
    while inputs.numel() // groups > (1 << 24):
        groups *= 2
    if inputs.numel() % groups:
        raise ValueError("Cannot split activation samples for percentile calibration")
    grouped = inputs.reshape(groups, -1)
    a_upper = torch.stack([torch.quantile(part, pct) for part in grouped], dim=-1).mean(dim=-1)
    a_lower = torch.stack([torch.quantile(part, 1 - pct) for part in grouped], dim=-1).mean(dim=-1)
    activation_scales, activation_zeros = candidate_grid(
        a_upper[0] - a_lower[0], a_upper[1] - a_lower[1], activation_bits,
        kind="activation", minimum_scale=1e-4,
    )

    def quantize(values, scale, zero, bits):
        codes = (values / scale).round() + zero
        return (codes.clamp(0, (1 << bits) - 1) - zero) * scale

    if not fixed_weight:
        weight_similarity = torch.empty((candidates, weight.shape[0]), device=device)
        for first in range(0, candidates, candidate_batch_size):
            last = min(first + candidate_batch_size, candidates)
            w = quantize(
                weight.unsqueeze(0), weight_scales[first:last, :, None],
                weight_zeros[first:last, :, None], weight_bits,
            )
            weight_similarity[first:last] = -(w - weight.unsqueeze(0)).square().mean(dim=-1)
        best_w = weight_similarity.topk(k=1, dim=0).indices.squeeze(0)
        rows = torch.arange(weight.shape[0], device=device)
        w_scale, w_zero = weight_scales[best_w, rows], weight_zeros[best_w, rows]

    activation_similarity = torch.zeros(candidates, device=device)
    for first in range(0, candidates, candidate_batch_size):
        last = min(first + candidate_batch_size, candidates)
        for start in range(0, inputs.shape[0], batch_size):
            batch = inputs[start:start + batch_size]
            scales = activation_scales[first:last].reshape(*([1] * batch.ndim), -1)
            zeros = activation_zeros[first:last].reshape(*([1] * batch.ndim), -1)
            reconstructed = quantize(batch.unsqueeze(-1), scales, zeros, activation_bits)
            activation_similarity[first:last] -= (
                reconstructed - batch.unsqueeze(-1)
            ).square().reshape(-1, last - first).mean(dim=0) * batch.shape[0]
    best_a = activation_similarity.topk(k=1).indices.squeeze(0)
    a_scale, a_zero = activation_scales[best_a], activation_zeros[best_a]

    for _ in range(search_rounds):
        if fixed_weight:
            quantized_weight = weight
        else:
            weight_similarity.zero_()
            for start in range(0, inputs.shape[0], batch_size):
                batch = inputs[start:start + batch_size]
                raw = F.linear(batch, weight, bias)
                quantized_input = quantize(batch, a_scale, a_zero, activation_bits)
                for first in range(0, candidates, candidate_batch_size):
                    last = min(first + candidate_batch_size, candidates)
                    w = quantize(weight.unsqueeze(0), weight_scales[first:last, :, None],
                                 weight_zeros[first:last, :, None], weight_bits)
                    repeated_bias = None if bias is None else bias.repeat(last - first)
                    output = F.linear(quantized_input, w.reshape(-1, weight.shape[-1]), repeated_bias)
                    output = output.reshape(*batch.shape[:-1], last - first, weight.shape[0])
                    axes = tuple(range(output.ndim - 2))
                    weight_similarity[first:last] -= (
                        output - raw.unsqueeze(-2)
                    ).square().mean(dim=axes) * batch.shape[0]
            best_w = weight_similarity.topk(k=1, dim=0).indices.squeeze(0)
            w_scale, w_zero = weight_scales[best_w, rows], weight_zeros[best_w, rows]
            quantized_weight = quantize(weight, w_scale[:, None], w_zero[:, None], weight_bits)
        activation_similarity.zero_()
        for start in range(0, inputs.shape[0], batch_size):
            batch = inputs[start:start + batch_size]
            raw = F.linear(batch, weight, bias)
            for first in range(0, candidates, candidate_batch_size):
                last = min(first + candidate_batch_size, candidates)
                shape = [1] * (batch.ndim - 1) + [last - first, 1]
                scales = activation_scales[first:last].reshape(*shape)
                zeros = activation_zeros[first:last].reshape(*shape)
                quantized_input = quantize(batch.unsqueeze(-2), scales, zeros, activation_bits)
                output = F.linear(quantized_input, quantized_weight, bias)
                axes = tuple(range(output.ndim - 2)) + (output.ndim - 1,)
                activation_similarity[first:last] -= (
                    output - raw.unsqueeze(-2)
                ).square().mean(dim=axes) * batch.shape[0]
        best_a = activation_similarity.topk(k=1).indices.squeeze(0)
        a_scale, a_zero = activation_scales[best_a], activation_zeros[best_a]
    if token_wise and inputs.ndim == 3:
        a_scale = a_scale.expand(1, inputs.shape[1], 1).clone()
    weight_grid = None if fixed_weight else (w_scale[:, None], w_zero[:, None])
    return weight_grid, (a_scale, a_zero)


@torch.no_grad()
def search_matmul_activation_parameters(
    left, right, bits, *, token_wise, candidates=128, search_rounds=3,
    batch_size=32, candidate_batch_size=4,
):
    """Search the released per-head matmul output-MSE quantization grids."""
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
        raise ValueError("activation bits must be an integer from 2 through 16")
    if not isinstance(token_wise, bool):
        raise ValueError("token_wise must be a boolean")
    for name, value in (("candidates", candidates), ("search_rounds", search_rounds),
                        ("batch_size", batch_size), ("candidate_batch_size", candidate_batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
            or not left.is_floating_point() or not right.is_floating_point()
            or left.ndim != 4 or right.ndim != 4
            or left.shape[:2] != right.shape[:2] or left.shape[-1] != right.shape[-2]
            or left.numel() == 0 or right.numel() == 0 or left.device != right.device):
        raise ValueError("Expected compatible non-empty [batch, head, row, column] tensors")
    left, right = left.detach().float(), right.detach().float()
    if not torch.isfinite(left).all().item() or not torch.isfinite(right).all().item():
        raise ValueError("Matmul calibration inputs must be finite")
    levels = (1 << bits) - 1
    heads = left.shape[1]
    device = left.device

    def bounds(values):
        head_values = values.transpose(0, 1).contiguous().reshape(heads, 1, -1)
        if head_values.numel() > (1 << 24):
            raise ValueError("Matmul calibration input exceeds torch.quantile's input limit")
        pct = torch.tensor([0.99, 0.99999], device=device)
        upper = torch.quantile(head_values, pct, dim=-1).mean(dim=-1)
        lower = torch.quantile(head_values, 1 - pct, dim=-1).mean(dim=-1)
        steps = torch.linspace(0, 1, candidates + 1, device=device).unsqueeze(-1)
        return (
            upper[0] + steps * (upper[1] - upper[0]),
            lower[1] + steps * (lower[0] - lower[1]),
        )

    def grid(upper, lower):
        scale = (upper - lower) / levels
        if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
            raise ValueError("Matmul percentile candidates produced invalid scales")
        return scale, -(lower / scale).round()

    def quantize(values, scale, zero_point):
        codes = (values / scale).round() + zero_point
        return (codes.clamp(0, levels) - zero_point) * scale

    def choose(operand, scales, zeros, other_scale, other_zero):
        scores = torch.zeros((candidates, heads), device=device)
        for start in range(0, left.shape[0], batch_size):
            a, b = left[start:start + batch_size], right[start:start + batch_size]
            raw = a @ b
            other_scale = other_scale.view(1, heads, 1, 1)
            other_zero = other_zero.view(1, heads, 1, 1)
            other = quantize(b if operand == "left" else a, other_scale, other_zero)
            for first in range(0, candidates, candidate_batch_size):
                last = min(first + candidate_batch_size, candidates)
                s = scales[first:last, None, :, None, None]
                z = zeros[first:last, None, :, None, None]
                values = (a if operand == "left" else b).unsqueeze(0)
                current = quantize(values, s, z)
                output = current @ other.unsqueeze(0) if operand == "left" else other.unsqueeze(0) @ current
                scores[first:last] -= (output - raw.unsqueeze(0)).square().mean(dim=(1, 3, 4)) * a.shape[0]
        best = scores.argmax(dim=0)
        column = torch.arange(heads, device=device)
        return best, scales[best, column], zeros[best, column]

    left_upper, left_lower = bounds(left)
    right_upper, right_lower = bounds(right)
    left_scales, left_zeros = grid(left_upper, left_lower)
    right_scales, right_zeros = grid(right_upper, right_lower)
    left_scale, left_zero = left_scales[-2], left_zeros[-2]
    right_scale, right_zero = right_scales[-2], right_zeros[-2]
    left_best, left_scale, left_zero = choose("left", left_scales, left_zeros, right_scale, right_zero)
    right_best, right_scale, right_zero = choose("right", right_scales, right_zeros, left_scale, left_zero)
    column = torch.arange(heads, device=device)
    for _ in range(search_rounds):
        for fixed_upper in (True, False):
            upper = left_upper[left_best, column].unsqueeze(0) if fixed_upper else left_upper
            lower = left_lower if fixed_upper else left_lower[left_best, column].unsqueeze(0)
            left_scales, left_zeros = grid(upper, lower)
            left_best, left_scale, left_zero = choose("left", left_scales, left_zeros, right_scale, right_zero)
        for fixed_upper in (True, False):
            upper = right_upper[right_best, column].unsqueeze(0) if fixed_upper else right_upper
            lower = right_lower if fixed_upper else right_lower[right_best, column].unsqueeze(0)
            right_scales, right_zeros = grid(upper, lower)
            right_best, right_scale, right_zero = choose("right", right_scales, right_zeros, left_scale, left_zero)
    left_scale = left_scale.view(1, heads, 1, 1)
    right_scale = right_scale.view(1, heads, 1, 1)
    if token_wise:
        left_scale = left_scale.expand(1, heads, left.shape[-2], 1).clone()
        right_scale = right_scale.expand(1, heads, 1, right.shape[-1]).clone()
    return (
        (left_scale, left_zero.view(1, heads, 1, 1)),
        (right_scale, right_zero.view(1, heads, 1, 1)),
    )


@torch.no_grad()
def reparameterize_layernorm_linear(norm, weight, bias, channel_scale, channel_zero_point):
    """Apply FIMA-Q's channel-wise LayerNorm-to-linear reparameterization."""
    if not isinstance(norm, nn.LayerNorm) or norm.weight is None or norm.bias is None:
        raise ValueError("A LayerNorm with affine weight and bias is required")
    if not isinstance(weight, nn.Parameter) or not isinstance(bias, nn.Parameter):
        raise TypeError("The projection must have weight and bias parameters")
    channels = norm.weight.numel()
    if weight.ndim != 2 or weight.shape[1] != channels or bias.shape != weight.shape[:1]:
        raise ValueError("LayerNorm and projection channel dimensions do not match")
    if not isinstance(channel_scale, torch.Tensor) or not isinstance(channel_zero_point, torch.Tensor):
        raise TypeError("Channel quantization parameters must be tensors")
    if channel_scale.shape != (channels,) or channel_zero_point.shape != (channels,):
        raise ValueError("Expected one scale and zero point per input channel")
    if weight.device != norm.weight.device or bias.device != weight.device:
        raise ValueError("LayerNorm and projection parameters must be on the same device")
    scale = channel_scale.detach().to(device=weight.device, dtype=torch.float32)
    zero_point = channel_zero_point.detach().to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
        raise ValueError("Channel scales must be finite and positive")
    if not torch.isfinite(zero_point).all().item():
        raise ValueError("Channel zero points must be finite")
    target_scale = scale.mean().reshape(1)
    target_zero_point = zero_point.mean().round().reshape(1)
    ratio = scale / target_scale
    shift = (-zero_point * scale) / ratio + target_zero_point * target_scale
    new_norm_weight = (norm.weight.float() / ratio).to(norm.weight.dtype)
    new_norm_bias = (norm.bias.float() / ratio - shift).to(norm.bias.dtype)
    new_weight_float = weight.float() * ratio.unsqueeze(0)
    new_weight = new_weight_float.to(weight.dtype)
    new_bias = (bias.float() + new_weight_float.matmul(shift)).to(bias.dtype)
    for value in (new_norm_weight, new_norm_bias, new_weight, new_bias):
        if not torch.isfinite(value).all().item():
            raise ValueError("LayerNorm reparameterization produced non-finite parameters")
    norm.weight.copy_(new_norm_weight)
    norm.bias.copy_(new_norm_bias)
    weight.copy_(new_weight)
    bias.copy_(new_bias)
    return target_scale, target_zero_point


def _clip_quantization_transformers(model, quantize_image, quantize_text):
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    if not quantize_image and not quantize_text:
        raise ValueError("At least one CLIP encoder must be selected")
    return tuple(
        (encoder, prefix, transformer)
        for enabled, encoder, prefix, transformer in (
            (quantize_image, "image", "visual.transformer", model.visual.transformer),
            (quantize_text, "text", "transformer", model.transformer),
        )
        if enabled
    )


def reparameterize_clip_layernorms(model, image_batches, tokens, activation_bits, *,
                                  quantize_image=True, quantize_text=True):
    """Search and apply W=A LayerNorm reparameterization to selected encoders."""
    if getattr(model, "_clip_quant_reparameterized", False):
        raise ValueError("This CLIP model has already been reparameterized")
    if any(isinstance(module, AffineActivationQuantizer) for module in model.modules()):
        raise ValueError("LayerNorm reparameterization requires an unquantized model")
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.numel() == 0:
        raise ValueError("A non-empty batch of CLIP text tokens is required")
    device = next(model.parameters()).device
    records = []
    handles = []
    for encoder, _prefix, transformer in _clip_quantization_transformers(
        model, quantize_image, quantize_text
    ):
        for block in transformer.resblocks:
            for norm, weight, bias in (
                (block.ln_1, block.attn.in_proj_weight, block.attn.in_proj_bias),
                (block.ln_2, block.mlp.c_fc.weight, block.mlp.c_fc.bias),
            ):
                samples = []
                records.append((encoder, norm, weight, bias, samples))

                def capture(_module, _args, output, destination=samples):
                    destination.append(output.detach().movedim(1, 0).cpu())

                handles.append(norm.register_forward_hook(capture))
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            if quantize_text:
                model.encode_text(tokens.to(device))
            seen = False
            for batch in image_batches:
                if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0:
                    raise ValueError("Expected non-empty image calibration batches")
                if quantize_image:
                    model.encode_image(batch.to(device))
                seen = True
            if not seen:
                raise ValueError("At least one image calibration batch is required")
    finally:
        for handle in handles:
            handle.remove()
        for module, training in states:
            module.training = training
    for _encoder, norm, weight, bias, samples in records:
        if not samples:
            raise RuntimeError("Could not capture LayerNorm calibration activations")
        values = torch.cat(samples, dim=0).to(device)
        scale, zero_point = search_channelwise_activation_parameters(values, activation_bits)
        reparameterize_layernorm_linear(norm, weight, bias, scale, zero_point)
    model._clip_quant_reparameterized = True


class MinMaxActivationObserver(nn.Module):
    """Collect per-tensor extrema without retaining calibration activations."""

    def __init__(self, bits):
        super().__init__()
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
            raise ValueError("activation bits must be an integer from 2 through 16")
        self.bits = bits
        self.register_buffer("minimum", torch.tensor(float("inf")))
        self.register_buffer("maximum", torch.tensor(float("-inf")))

    def forward(self, values):
        if not values.is_floating_point() or values.numel() == 0:
            raise ValueError("calibration activations must be non-empty and floating point")
        values_detached = values.detach().float()
        if not torch.isfinite(values_detached).all().item():
            raise ValueError("calibration activations must be finite")
        self.minimum.copy_(torch.minimum(self.minimum, values_detached.amin()))
        self.maximum.copy_(torch.maximum(self.maximum, values_detached.amax()))
        return values

    def finalize(self):
        if not torch.isfinite(self.minimum).item() or not torch.isfinite(self.maximum).item():
            raise ValueError("activation observer has not collected calibration data")
        zero = self.minimum.new_zeros(())
        minimum = torch.minimum(self.minimum, zero)
        maximum = torch.maximum(self.maximum, zero)
        scale, zero_point = _minmax_parameters_from_bounds(minimum, maximum, self.bits)
        return AffineActivationQuantizer(self.bits, scale, zero_point)


def _activation_tensor_summary(values):
    values = values.detach()
    if not values.numel():
        return "empty"
    finite = values[torch.isfinite(values)]
    finite_min = finite.amin().item() if finite.numel() else None
    finite_max = finite.amax().item() if finite.numel() else None
    return (
        f"min={values.amin().item()}, max={values.amax().item()}, "
        f"mean={values.float().mean().item()}, std={values.float().std(unbiased=False).item()}, "
        f"finite_min={finite_min}, finite_max={finite_max}, "
        f"nan_count={torch.isnan(values).sum().item()}, "
        f"inf_count={torch.isinf(values).sum().item()}, "
        f"zero_count={(values == 0).sum().item()}, "
        f"negative_count={(values < 0).sum().item()}"
    )


class ReconstructionNonFiniteError(RuntimeError):
    """A non-finite reconstruction value must stop the entire run."""


class ActivationScaleNonFiniteError(ReconstructionNonFiniteError):
    """A non-finite scale/gradient must stop the run, not skip a combination."""


def reconstruction_failure(
    name, *, phase, iteration, loss=None, inputs=None,
    weight_parameters=(), activation_parameters=(), gradients_available=False,
):
    def gradient_norm(parameters):
        if not gradients_available:
            return "unavailable (current backward not completed)"
        gradients = [parameter.grad.detach().double().square().sum()
                     for parameter in parameters if parameter.grad is not None]
        return (
            torch.stack(gradients).sum().sqrt().item()
            if gradients else "unavailable (no current gradient)"
        )

    loss_value = "unavailable (loss not computed)" if loss is None else loss.detach().item()
    input_summary = "unavailable" if inputs is None else (
        f"shape={tuple(inputs.shape)}, {_activation_tensor_summary(inputs)}"
    )
    print(
        f"Activation failure: {name}, phase={phase}, iteration={iteration}, "
        f"loss={loss_value}, weight_gradient_norm={gradient_norm(weight_parameters)}, "
        f"activation_gradient_norm={gradient_norm(activation_parameters)}, "
        f"input: {input_summary}",
        flush=True,
    )


@torch.no_grad()
def check_reconstruction_finite(
    named_values, *, name, phase, iteration, loss=None, inputs=None,
    weight_parameters=(), activation_parameters=(), gradients_available=False,
):
    for value_name, value in named_values:
        if not torch.isfinite(value).all().item():
            reconstruction_failure(
                name, phase=phase, iteration=iteration, loss=loss, inputs=inputs,
                weight_parameters=weight_parameters, activation_parameters=activation_parameters,
                gradients_available=gradients_available,
            )
            raise ReconstructionNonFiniteError(
                f"{name}: non-finite {value_name} (phase={phase}, iteration={iteration}; "
                f"{_activation_tensor_summary(value)})"
            )


@torch.no_grad()
def check_activation_quantizer_state(
    named_quantizers, *, phase, iteration=None, check_gradients=False,
    loss=None, inputs=None, weight_parameters=(),
):
    """Diagnose invalid scales without changing the released optimization rule.

    FIMA-Q and LS-ViT clamp calibration candidates, not learned scales:
    https://github.com/ShiheWang/FIMA-Q/blob/64c4b00a368d7cbbea635cb26bc7f3ab56fb1b26/utils/block_recon.py
    https://github.com/hhh7748/LS-ViT/blob/a51a2f201c526fcab6b0bcde6b674b8b5001af59/utils/block_recon.py
    """
    named_quantizers = tuple(named_quantizers)
    weight_parameters = tuple(weight_parameters)
    if check_gradients:
        check_reconstruction_finite(
            [(f"weight gradient {index}", parameter.grad)
             for index, parameter in enumerate(weight_parameters) if parameter.grad is not None],
            name="weight rounding", phase=phase, iteration=iteration, loss=loss, inputs=inputs,
            weight_parameters=weight_parameters,
            activation_parameters=[module.scale for _, module in named_quantizers],
            gradients_available=True,
        )
    if not named_quantizers:
        return
    scales = torch.cat([quantizer.scale.detach().reshape(-1) for _, quantizer in named_quantizers])
    valid = torch.isfinite(scales) & (scales > 0)
    gradients = [
        quantizer.scale.grad.detach().reshape(-1)
        for _, quantizer in named_quantizers if quantizer.scale.grad is not None
    ] if check_gradients else []
    valid_checks = [valid.all()]
    if gradients:
        valid_checks.append(torch.isfinite(torch.cat(gradients)).all())
    if torch.stack(valid_checks).all().item():
        return
    nonpositive_error = None
    for name, quantizer in named_quantizers:
        scale = quantizer.scale.detach()
        gradient = quantizer.scale.grad if check_gradients else None
        invalid_scale = not (torch.isfinite(scale) & (scale > 0)).all().item()
        invalid_gradient = (
            check_gradients and gradient is not None
            and not torch.isfinite(gradient).all().item()
        )
        if invalid_scale or invalid_gradient:
            gradient_summary = (
                "unavailable" if gradient is None else _activation_tensor_summary(gradient)
            )
            nonfinite = not torch.isfinite(scale).all().item() or invalid_gradient
            if nonfinite:
                reconstruction_failure(
                    name, phase=phase, iteration=iteration, loss=loss, inputs=inputs,
                    weight_parameters=weight_parameters,
                    activation_parameters=[module.scale for _, module in named_quantizers],
                    gradients_available=check_gradients,
                )
            error_type = ActivationScaleNonFiniteError if nonfinite else ValueError
            error = error_type(
                f"{name} has an invalid activation {'scale' if invalid_scale else 'scale gradient'} "
                f"(phase={phase}, iteration={iteration}; "
                f"scale_gradient_norm={'unavailable' if gradient is None else gradient.detach().double().norm().item()}; "
                f"scale: {_activation_tensor_summary(scale)}; gradient: {gradient_summary})"
            )
            if nonfinite:
                raise error
            if nonpositive_error is None:
                nonpositive_error = error
    if nonpositive_error is not None:
        raise nonpositive_error


@torch.no_grad()
def project_activation_scales(
    model, named_quantizers, *, phase, iteration, loss, inputs, weight_parameters=(),
):
    """User-selected post-Adam projection; the released forward is unchanged."""
    named_quantizers = tuple(named_quantizers)
    # Reject non-finite values in every quantizer before projecting any scale.
    for name, quantizer in named_quantizers:
        if not torch.isfinite(quantizer.scale).all().item():
            reconstruction_failure(
                name, phase=phase, iteration=iteration, loss=loss, inputs=inputs,
                weight_parameters=weight_parameters,
                activation_parameters=[module.scale for _, module in named_quantizers],
                gradients_available=True,
            )
            gradient = quantizer.scale.grad
            raise ActivationScaleNonFiniteError(
                f"{name}: non-finite activation scale (phase={phase}, iteration={iteration}; "
                f"scale: {_activation_tensor_summary(quantizer.scale)}; "
                f"scale_gradient_norm={None if gradient is None else gradient.detach().double().norm().item()})"
            )
    summary = model.activation_scale_projection
    for name, quantizer in named_quantizers:
        violations = (quantizer.scale < summary["lower_bound"]).sum().item()
        if violations:
            minimum = quantizer.scale.amin().item()
            print(
                f"Activation scale projection: {name}, phase={phase}, iteration={iteration}, "
                f"pre_clamp_min={minimum}, violation_count={violations}",
                flush=True,
            )
            record = summary["quantizers"][name]
            record["intervention_count"] += 1
            record["projected_element_count"] += violations
            record["minimum_before_projection"] = (
                minimum if record["minimum_before_projection"] is None
                else min(record["minimum_before_projection"], minimum)
            )
            quantizer.scale.data.clamp_(min=summary["lower_bound"])


def summarize_activation_scale_projection(model, method):
    summary = model.activation_scale_projection
    summary["method"] = method
    print(f"{method}: activation scale projection summary (lower_bound={summary['lower_bound']})")
    for name, record in summary["quantizers"].items():
        record["projection_effect"] = (
            "this projection did not alter updates (0 interventions)"
            if record["intervention_count"] == 0 else "post-step projection applied"
        )
        print(f"  {name}: {record}", flush=True)
    summary["total_interventions"] = sum(
        record["intervention_count"] for record in summary["quantizers"].values()
    )
    if summary["total_interventions"] == 0:
        print(
            "No projection interventions: this projection did not alter updates; "
            "this does not establish equivalence to the full official implementation.",
            flush=True,
        )


def _initialize_activation_scale_projection(model):
    model.activation_scale_projection = {
        "lower_bound": 1e-4,
        "policy": "user-selected finite-first post-optimizer projection; not in released reconstruction",
        "quantizers": {
            name: {
                "initial_min": module.scale.amin().item(),
                "initial_max": module.scale.amax().item(),
                "intervention_count": 0,
                "projected_element_count": 0,
                "minimum_before_projection": None,
            }
            for name, module in model.named_modules()
            if isinstance(module, AffineActivationQuantizer)
        },
    }


class AffineActivationQuantizer(nn.Module):
    """Apply a calibrated unsigned integer grid and dequantize back to float."""

    def __init__(self, bits, scale, zero_point, *, qdrop_probability=0.5, learn_scale=False):
        # Affine grid and training-time QDrop follow the FIMA-Q uniform quantizer:
        # https://github.com/ShiheWang/FIMA-Q/blob/main/quantizers/uniform.py
        super().__init__()
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
            raise ValueError("activation bits must be an integer from 2 through 16")
        if (isinstance(qdrop_probability, bool)
                or not isinstance(qdrop_probability, (int, float))
                or not math.isfinite(qdrop_probability)
                or not 0 <= qdrop_probability <= 1):
            raise ValueError("qdrop_probability must be finite and in [0, 1]")
        if not isinstance(learn_scale, bool):
            raise ValueError("learn_scale must be a boolean")
        if not isinstance(scale, torch.Tensor) or not isinstance(zero_point, torch.Tensor):
            raise TypeError("scale and zero_point must be tensors")
        if scale.numel() == 0 or zero_point.numel() == 0:
            raise ValueError("scale and zero_point must not be empty")
        if scale.device != zero_point.device:
            raise ValueError("scale and zero_point must be on the same device")
        scale = scale.detach().float()
        zero_point = zero_point.detach().float()
        if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
            raise ValueError(
                "Activation scale must be finite and strictly positive "
                f"(phase=initialization; {_activation_tensor_summary(scale)})"
            )
        if not torch.isfinite(zero_point).all().item():
            raise ValueError("zero_point must be finite")
        try:
            torch.broadcast_shapes(scale.shape, zero_point.shape)
        except RuntimeError as error:
            raise ValueError("scale and zero_point must be broadcastable") from error
        self.bits = bits
        self.qdrop_probability = qdrop_probability
        self.qdrop_enabled = False
        self.enabled = True
        self.scale = nn.Parameter(scale.clone(), requires_grad=learn_scale)
        self.register_buffer("zero_point", zero_point.clone())

    def forward(self, values):
        if not values.is_floating_point():
            raise TypeError("activation input must be floating point")
        if not self.enabled:
            return values
        scale = self.scale.to(dtype=torch.float32)
        zero_point = self.zero_point.round()
        normalized = values.float() / scale
        if self.qdrop_enabled:
            rounded = normalized + (normalized.round() - normalized).detach()
        else:
            rounded = normalized.round()
        codes = (rounded + zero_point).clamp(0, (1 << self.bits) - 1)
        dequantized = ((codes - zero_point) * scale).to(dtype=values.dtype)
        if self.qdrop_enabled and self.qdrop_probability < 1:
            # Official QDrop uses this probability to retain quantized values.
            mask = torch.rand_like(values) < self.qdrop_probability
            return torch.where(mask, dequantized, values)
        return dequantized


class LearnedWeightQuantizer(nn.Module):
    """Learn AdaRound targets on a calibrated per-output-channel grid."""

    def __init__(self, weight, bits, grid=None):
        super().__init__()
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
            raise ValueError("weight bits must be an integer from 2 through 16")
        if weight.ndim < 2 or not weight.numel() or not weight.is_floating_point():
            raise ValueError("Expected a non-empty floating-point weight")
        self.weight_shape = tuple(weight.shape)
        values = weight.detach().to(
            dtype=torch.float64 if weight.dtype == torch.float64 else torch.float32
        ).reshape(weight.shape[0], -1)
        if not torch.isfinite(values).all().item():
            raise ValueError("Weights must contain only finite values")
        if grid is None:
            qmax = (1 << (bits - 1)) - 1
            maximum = values.abs().amax(dim=1, keepdim=True)
            maximum = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
            scale = maximum / qmax
            zero = torch.full_like(scale, qmax)
            self.levels = 2 * qmax
        else:
            if not isinstance(grid, (tuple, list)) or len(grid) != 2:
                raise ValueError("Weight grid must contain scale and zero point")
            scale, zero = grid
            if not isinstance(scale, torch.Tensor) or not isinstance(zero, torch.Tensor):
                raise TypeError("Weight scale and zero point must be tensors")
            expected = (weight.shape[0],) + (1,) * (weight.ndim - 1)
            if scale.shape not in ((weight.shape[0], 1), expected) or zero.shape != scale.shape:
                raise ValueError("Expected one weight scale and zero point per output channel")
            scale = scale.detach().to(values).reshape(weight.shape[0], 1)
            zero = zero.detach().to(values).reshape(weight.shape[0], 1)
            if (not torch.isfinite(scale).all().item() or (scale <= 0).any().item()
                    or not torch.isfinite(zero).all().item()):
                raise ValueError("Weight grid must have finite positive scales and finite zero points")
            self.levels = (1 << bits) - 1
        self.register_buffer("scale", scale.clone())
        self.register_buffer("zero_point", zero.clone())
        normalized = values / self.scale
        self.register_buffer("floor", normalized.floor())
        fraction = normalized - self.floor
        probability = ((fraction + 0.1) / 1.2).clamp(1e-6, 1 - 1e-6)
        self.alpha = nn.Parameter(torch.logit(probability))

    def rounding(self):
        return (torch.sigmoid(self.alpha) * 1.2 - 0.1).clamp(0, 1)

    def forward(self, hard=False):
        rounding = (self.alpha >= 0).to(self.alpha.dtype) if hard else self.rounding()
        codes = (self.floor + rounding + self.zero_point).clamp(0, self.levels)
        return ((codes - self.zero_point) * self.scale).reshape(self.weight_shape)

    def export_rounding(self, *, transpose=False):
        """Capture pre-clamp decisions, which materialized saturated weights lose."""
        def layout(value):
            value = value.detach().reshape(self.weight_shape)
            return (value.transpose(0, 1) if transpose else value).cpu().clone()

        shape = (self.weight_shape[0],) + (1,) * (len(self.weight_shape) - 1)
        scale = self.scale.detach().reshape(shape)
        zero = self.zero_point.detach().reshape(shape)
        if transpose:
            scale, zero = scale.transpose(0, 1), zero.transpose(0, 1)
        return {
            "hard_u": layout(self.alpha >= 0),
            "soft_h": layout(self.rounding()),
            "floor": layout(self.floor),
            "scale": scale.cpu().clone(),
            "zero_point": zero.cpu().clone(),
            "levels": self.levels,
        }


class WeightQuantizationGrid(nn.Module):
    """Persistent affine weight grid, including a finite-grid verifier."""

    def __init__(self, bits, scale, zero_point):
        super().__init__()
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
            raise ValueError("weight bits must be an integer from 2 through 16")
        if not isinstance(scale, torch.Tensor) or not isinstance(zero_point, torch.Tensor):
            raise TypeError("Weight scale and zero point must be tensors")
        if scale.shape != zero_point.shape or scale.numel() == 0:
            raise ValueError("Weight scale and zero point must have matching non-empty shapes")
        if scale.device != zero_point.device:
            raise ValueError("Weight scale and zero point must be on the same device")
        scale = scale.detach().to(dtype=torch.float64 if scale.dtype == torch.float64 else torch.float32)
        zero_point = zero_point.detach().to(dtype=scale.dtype)
        if (not torch.isfinite(scale).all().item() or (scale <= 0).any().item()
                or not torch.isfinite(zero_point).all().item()
                or (zero_point != zero_point.round()).any().item()):
            raise ValueError("Weight grid requires positive finite scales and integer zero points")
        self.bits = bits
        self.register_buffer("scale", scale.clone())
        self.register_buffer("zero_point", zero_point.clone())

    def _codes(self, weight):
        if not isinstance(weight, torch.Tensor) or not weight.is_floating_point() or not weight.numel():
            raise ValueError("Expected non-empty floating-point weights")
        if not torch.isfinite(weight).all().item():
            raise ValueError("Weights must contain only finite values")
        if weight.device != self.scale.device:
            raise ValueError("Weight and quantization grid must be on the same device")
        try:
            shape = torch.broadcast_shapes(weight.shape, self.scale.shape)
        except RuntimeError as error:
            raise ValueError("Weight grid does not match the weight shape") from error
        if shape != weight.shape:
            raise ValueError("Weight grid would expand the weight shape")
        return (weight.to(self.scale.dtype) / self.scale).round() + self.zero_point

    def quantize(self, weight):
        codes = self._codes(weight).clamp(0, (1 << self.bits) - 1)
        return ((codes - self.zero_point) * self.scale).to(weight.dtype)

    def verify(self, weight):
        codes = self._codes(weight)
        outside = (codes < 0) | (codes > (1 << self.bits) - 1)
        reconstructed = ((codes - self.zero_point) * self.scale).to(weight.dtype)
        error = (reconstructed.to(self.scale.dtype) - weight.to(self.scale.dtype)).abs()
        precision = torch.finfo(weight.dtype)
        tolerance = precision.eps * 4 * torch.maximum(weight.to(self.scale.dtype).abs(), self.scale) + precision.tiny
        off_grid = error > tolerance
        return {
            "bits": self.bits,
            "elements": weight.numel(),
            "out_of_range_count": int(outside.sum().item()),
            "off_grid_count": int(off_grid.sum().item()),
            "max_abs_error": float(error.max().item()),
            "valid": not (outside | off_grid).any().item(),
        }


class ActivationQuantizedLinear(nn.Linear):
    """Linear layer with an explicitly replaceable input quantizer."""

    def __init__(self, source, input_quantizer, *, sequence_first=False):
        if not isinstance(source, nn.Linear) or not isinstance(input_quantizer, nn.Module):
            raise TypeError("Expected a linear layer and an input quantizer")
        if not isinstance(sequence_first, bool):
            raise ValueError("sequence_first must be a boolean")
        with torch.random.fork_rng(devices=[]):
            super().__init__(source.in_features, source.out_features, bias=source.bias is not None)
        self.weight = source.weight
        self.bias = source.bias
        if hasattr(source, "weight_quantization_grid"):
            self.weight_quantization_grid = source.weight_quantization_grid
        self.input_quantizer = input_quantizer
        self.sequence_first = sequence_first
        self.train(source.training)

    def forward(self, values):
        if self.sequence_first:
            if values.ndim != 3:
                raise ValueError("Expected sequence-first [sequence, batch, feature] input")
            values = self.input_quantizer(values.transpose(0, 1)).transpose(0, 1)
        else:
            values = self.input_quantizer(values)
        return F.linear(values, self.weight, self.bias)


class ActivationQuantizedConv2d(nn.Conv2d):
    """Convolution layer with an explicitly replaceable input quantizer."""

    def __init__(self, source, input_quantizer):
        if not isinstance(source, nn.Conv2d) or not isinstance(input_quantizer, nn.Module):
            raise TypeError("Expected a convolution layer and an input quantizer")
        with torch.random.fork_rng(devices=[]):
            super().__init__(
                source.in_channels, source.out_channels, source.kernel_size,
                stride=source.stride, padding=source.padding, dilation=source.dilation,
                groups=source.groups, bias=source.bias is not None,
                padding_mode=source.padding_mode,
            )
        self.weight = source.weight
        self.bias = source.bias
        if hasattr(source, "weight_quantization_grid"):
            self.weight_quantization_grid = source.weight_quantization_grid
        self.input_quantizer = input_quantizer
        self.train(source.training)

    def forward(self, values):
        return self._conv_forward(self.input_quantizer(values), self.weight, self.bias)


class CLIPQuantizedAttention(nn.MultiheadAttention):
    """Expose the activation sites inside OpenAI CLIP self-attention.

    The quantizers default to identity and must be calibrated and installed by
    the caller before this module performs activation quantization.
    """

    def __init__(self, source):
        if not isinstance(source, nn.MultiheadAttention):
            raise TypeError("source must be a MultiheadAttention module")
        if (source.batch_first or not source._qkv_same_embed_dim
                or source.bias_k is not None or source.bias_v is not None
                or source.add_zero_attn):
            raise ValueError("Only standard sequence-first CLIP self-attention is supported")
        with torch.random.fork_rng(devices=[]):
            super().__init__(
                source.embed_dim, source.num_heads, dropout=source.dropout,
                bias=source.in_proj_bias is not None,
            )
        self.in_proj_weight = source.in_proj_weight
        self.in_proj_bias = source.in_proj_bias
        if hasattr(source, "in_proj_weight_quantization_grid"):
            self.in_proj_weight_quantization_grid = source.in_proj_weight_quantization_grid
        self.out_proj = source.out_proj
        self.qkv_input_quantizer = nn.Identity()
        self.query_quantizer = nn.Identity()
        self.key_quantizer = nn.Identity()
        self.probability_quantizer = nn.Identity()
        self.value_quantizer = nn.Identity()
        self.projection_input_quantizer = nn.Identity()
        self.train(source.training)

    def forward(
        self, query, key, value, key_padding_mask=None, need_weights=True,
        attn_mask=None, average_attn_weights=True, is_causal=False,
    ):
        if query is not key or query is not value or query.ndim != 3:
            raise ValueError("Expected sequence-first CLIP self-attention")
        if key_padding_mask is not None or need_weights or is_causal:
            raise ValueError("Unsupported attention arguments for CLIP quantization")
        length, batch, width = query.shape
        if width != self.embed_dim:
            raise ValueError("Attention input width does not match the embedding dimension")
        x = self.qkv_input_quantizer(query.transpose(0, 1))
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.query_quantizer(q)
        k = self.key_quantizer(k.transpose(-2, -1))
        scores = torch.matmul(q, k) * (self.head_dim ** -0.5)
        if attn_mask is not None:
            if attn_mask.ndim == 2 and attn_mask.shape == (length, length):
                mask = attn_mask
            elif attn_mask.ndim == 3 and attn_mask.shape == (
                batch * self.num_heads, length, length
            ):
                mask = attn_mask.reshape(batch, self.num_heads, length, length)
            else:
                raise ValueError("Unsupported CLIP attention mask shape")
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(mask, float("-inf"))
            elif mask.is_floating_point():
                scores = scores + mask.to(dtype=scores.dtype)
            else:
                raise TypeError("Attention mask must be boolean or floating point")
        probability = F.softmax(scores, dim=-1)
        probability = F.dropout(probability, p=self.dropout, training=self.training)
        probability = self.probability_quantizer(probability)
        v = self.value_quantizer(v)
        output = torch.matmul(probability, v)
        output = output.transpose(1, 2).reshape(batch, length, width)
        output = self.projection_input_quantizer(output)
        output = F.linear(output, self.out_proj.weight, self.out_proj.bias)
        return output.transpose(0, 1), None


def wrap_clip_activation_sites(model, *, quantize_image=True, quantize_text=True):
    """Expose CLIP activation sites without changing their initial FP behavior."""
    transformers = _clip_quantization_transformers(model, quantize_image, quantize_text)
    if quantize_image and isinstance(model.visual.conv1, ActivationQuantizedConv2d):
        raise ValueError("CLIP activation sites are already wrapped")
    for _encoder, _prefix, transformer in transformers:
        for block in transformer.resblocks:
            if (isinstance(block.attn, CLIPQuantizedAttention)
                    or isinstance(block.mlp.c_fc, ActivationQuantizedLinear)
                    or isinstance(block.mlp.c_proj, ActivationQuantizedLinear)):
                raise ValueError("CLIP activation sites are already wrapped")
    if quantize_image:
        model.visual.conv1 = ActivationQuantizedConv2d(model.visual.conv1, nn.Identity())
        model.visual.projection_input_quantizer = nn.Identity()
    if quantize_text:
        model.text_projection_input_quantizer = nn.Identity()
    for _encoder, _prefix, transformer in transformers:
        for block in transformer.resblocks:
            block.attn = CLIPQuantizedAttention(block.attn)
            block.mlp.c_fc = ActivationQuantizedLinear(block.mlp.c_fc, nn.Identity(), sequence_first=True)
            block.mlp.c_proj = ActivationQuantizedLinear(block.mlp.c_proj, nn.Identity(), sequence_first=True)


def calibrate_clip_linears(model, image_batches, tokens, weight_bits, activation_bits, *,
                           token_wise, fixed_weight=False,
                           quantize_image=True, quantize_text=True):
    """Calibrate CLIP linear and projection inputs against raw module outputs."""
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.numel() == 0:
        raise ValueError("A non-empty batch of CLIP text tokens is required")
    image_batches = tuple(image_batches)
    if not image_batches or any(
        not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0
        for batch in image_batches
    ):
        raise ValueError("Expected non-empty image calibration batches")
    sites = []
    for encoder, prefix, transformer in _clip_quantization_transformers(
        model, quantize_image, quantize_text
    ):
        for index, block in enumerate(transformer.resblocks):
            name = f"{prefix}.resblocks.{index}"
            if not isinstance(block.attn, CLIPQuantizedAttention):
                raise ValueError("CLIP attention must be wrapped before calibration")
            sites.extend((
                (encoder, block.attn, "qkv_input_quantizer",
                 block.attn.in_proj_weight, block.attn.in_proj_bias, f"{name}.attn.in_proj_weight"),
                (encoder, block.attn, "projection_input_quantizer",
                 block.attn.out_proj.weight, block.attn.out_proj.bias, f"{name}.attn.out_proj.weight"),
            ))
            for layer in ("c_fc", "c_proj"):
                linear = getattr(block.mlp, layer)
                if not isinstance(linear, ActivationQuantizedLinear):
                    raise ValueError("CLIP MLP layers must be wrapped before calibration")
                sites.append((
                    encoder, linear, "input_quantizer", linear.weight, linear.bias,
                    f"{name}.mlp.{layer}.weight",
                ))
    if quantize_image:
        sites.append((
            "image", model.visual, "projection_input_quantizer", model.visual.proj.transpose(0, 1),
            None, "visual.proj",
        ))
    if quantize_text:
        sites.append((
            "text", model, "text_projection_input_quantizer", model.text_projection.transpose(0, 1),
            None, "text_projection",
        ))
    device = next(model.parameters()).device
    active_quantizers = [
        (module, module.enabled)
        for module in model.modules() if isinstance(module, AffineActivationQuantizer)
    ]
    states = [(module, module.training) for module in model.modules()]
    pending = []
    grids = {}
    model.eval()
    try:
        for module, _ in active_quantizers:
            module.enabled = False
        for encoder, owner, attribute, weight, bias, name in sites:
            captured = []

            def capture(_module, inputs, _output):
                captured.append(inputs[0].detach().cpu())

            handle = getattr(owner, attribute).register_forward_hook(capture)
            try:
                with torch.no_grad():
                    if encoder == "image":
                        for images in image_batches:
                            model.encode_image(images.to(device))
                    else:
                        model.encode_text(tokens.to(device))
            finally:
                handle.remove()
            if not captured:
                raise RuntimeError(f"No calibration activations captured for {name}")
            inputs = torch.cat(captured, dim=0).to(device)
            try:
                weight_grid, activation_grid = search_linear_quantization_parameters(
                    inputs, weight, bias, weight_bits, activation_bits, token_wise=token_wise,
                    fixed_weight=fixed_weight,
                )
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            scale, zero = activation_grid
            pending.append((owner, attribute, AffineActivationQuantizer(
                activation_bits, scale, zero, learn_scale=True
            )))
            if weight_grid is not None:
                grids[name] = weight_grid
    finally:
        for module, enabled in active_quantizers:
            module.enabled = enabled
        for module, training in states:
            module.training = training
    for owner, attribute, quantizer in pending:
        setattr(owner, attribute, quantizer)
    return grids


@torch.no_grad()
def calibrate_clip_patch(model, image_batches, weight_bits, *, candidates=128,
                         batch_size=32, candidate_batch_size=4):
    """Calibrate CLIP's non-overlapping patch convolution with its official A8 grid."""
    conv = model.visual.conv1
    if not isinstance(conv, ActivationQuantizedConv2d):
        raise ValueError("CLIP patch convolution must be wrapped before calibration")
    if (conv.groups != 1 or conv.padding != (0, 0) or conv.dilation != (1, 1)
            or conv.stride != conv.kernel_size or conv.padding_mode != "zeros"):
        raise ValueError("Expected CLIP's non-overlapping unpadded patch convolution")
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
           for v in (candidates, batch_size, candidate_batch_size)) or candidates < 2:
        raise ValueError("Invalid patch calibration search settings")
    device = conv.weight.device
    patches = []
    maximum = None
    for images in image_batches:
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("Expected non-empty image calibration batches")
        if images.shape[-2] % conv.kernel_size[0] or images.shape[-1] % conv.kernel_size[1]:
            raise ValueError("Image dimensions must be divisible by the patch size")
        images = images.to(device).float()
        if not torch.isfinite(images).all().item():
            raise ValueError("Patch calibration images must be finite")
        batch_maximum = images.abs().amax()
        maximum = batch_maximum if maximum is None else torch.maximum(maximum, batch_maximum)
        patches.append(F.unfold(images, conv.kernel_size, stride=conv.stride).transpose(1, 2).cpu())
    if not patches:
        raise ValueError("At least one image calibration batch is required")
    activation_scale = maximum.reshape(1, 1, 1, 1) / 127.5
    if not torch.isfinite(activation_scale).all().item() or (activation_scale <= 0).any().item():
        raise ValueError("Patch calibration produced an invalid A8 scale")
    weight = conv.weight.detach().float().reshape(conv.out_channels, -1)
    bias = None if conv.bias is None else conv.bias.detach().float()
    if not torch.isfinite(weight).all().item() or (bias is not None and not torch.isfinite(bias).all().item()):
        raise ValueError("Patch convolution parameters must be finite")
    pct = torch.tensor(
        [0.99 + (0.9999 - 0.99) * (i / (candidates - 1)) ** 0.5
         for i in range(candidates)] + [1.0], device=device,
    )
    upper = torch.quantile(weight, pct, dim=-1)
    lower = torch.quantile(weight, 1 - pct, dim=-1)
    levels = (1 << weight_bits) - 1

    def grid(upper_bound, lower_bound):
        scale = (upper_bound - lower_bound) / levels
        if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
            raise ValueError("Patch weight percentile candidates produced invalid scales")
        return scale, -(lower_bound / scale).round()

    def choose(scales, zeros):
        scores = torch.zeros((candidates, conv.out_channels), device=device)
        for sample in patches:
            for start in range(0, sample.shape[0], batch_size):
                values = sample[start:start + batch_size].to(device)
                raw = F.linear(values, weight, bias)
                a_scale = activation_scale.reshape(())
                codes = (values / a_scale).round().clamp(-128, 127)
                quantized_input = codes * a_scale
                for first in range(0, candidates, candidate_batch_size):
                    last = min(first + candidate_batch_size, candidates)
                    s = scales[first:last, :, None]
                    z = zeros[first:last, :, None]
                    q = ((weight.unsqueeze(0) / s).round() + z).clamp(0, levels)
                    w = (q - z) * s
                    repeated_bias = None if bias is None else bias.repeat(last - first)
                    output = F.linear(quantized_input, w.reshape(-1, weight.shape[-1]), repeated_bias)
                    output = output.reshape(*values.shape[:-1], last - first, conv.out_channels)
                    scores[first:last] -= (
                        output - raw.unsqueeze(-2)
                    ).square().mean(dim=(0, 1)) * values.shape[0]
        best = scores.argmax(dim=0)
        columns = torch.arange(conv.out_channels, device=device)
        return best, scales[best, columns], zeros[best, columns]

    scales, zeros = grid(upper, lower)
    best, w_scale, w_zero = choose(scales, zeros)
    columns = torch.arange(conv.out_channels, device=device)
    for fixed_upper in (True, False):
        current_upper = upper[best, columns].unsqueeze(0) if fixed_upper else upper
        current_lower = lower if fixed_upper else lower[best, columns].unsqueeze(0)
        scales, zeros = grid(current_upper, current_lower)
        best, w_scale, w_zero = choose(scales, zeros)
    conv.input_quantizer = AffineActivationQuantizer(
        8, activation_scale, activation_scale.new_full((1, 1, 1, 1), 128), learn_scale=True
    )
    return w_scale[:, None, None, None], w_zero[:, None, None, None]


def calibrate_clip_attention_matmuls(model, image_batches, tokens, bits, *, token_wise,
                                   quantize_image=True, quantize_text=True):
    """Calibrate attention matmul operands from raw valid images and text prompts."""
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.numel() == 0:
        raise ValueError("A non-empty batch of CLIP text tokens is required")
    image_batches = tuple(image_batches)
    if not image_batches or any(
        not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0
        for batch in image_batches
    ):
        raise ValueError("Expected non-empty image calibration batches")
    device = next(model.parameters()).device
    quantizers = [
        (module, module.enabled)
        for module in model.modules() if isinstance(module, AffineActivationQuantizer)
    ]
    states = [(module, module.training) for module in model.modules()]
    pending = []
    model.eval()
    try:
        for module, _ in quantizers:
            module.enabled = False
        for encoder, _prefix, transformer in _clip_quantization_transformers(
            model, quantize_image, quantize_text
        ):
            for block in transformer.resblocks:
                attention = block.attn
                if not isinstance(attention, CLIPQuantizedAttention):
                    raise ValueError("CLIP attention must be wrapped before calibration")
                names = (
                    "query_quantizer", "key_quantizer",
                    "probability_quantizer", "value_quantizer",
                )
                captured = {name: [] for name in names}
                handles = []
                for name in names:
                    def capture(_module, inputs, _output, destination=captured[name]):
                        destination.append(inputs[0].detach().cpu())

                    handles.append(getattr(attention, name).register_forward_hook(capture))
                try:
                    with torch.no_grad():
                        if encoder == "image":
                            for images in image_batches:
                                model.encode_image(images.to(device))
                        else:
                            model.encode_text(tokens.to(device))
                finally:
                    for handle in handles:
                        handle.remove()
                if any(not captured[name] for name in names):
                    raise RuntimeError("Could not capture attention calibration operands")
                operands = [torch.cat(captured[name], dim=0).to(device) for name in names]
                query_key = search_matmul_activation_parameters(
                    operands[0], operands[1], bits, token_wise=token_wise
                )
                probability_value = search_matmul_activation_parameters(
                    operands[2], operands[3], bits, token_wise=token_wise
                )
                parameters = query_key + probability_value
                pending.append((
                    attention, names,
                    [AffineActivationQuantizer(bits, scale, zero, learn_scale=True)
                     for scale, zero in parameters],
                ))
    finally:
        for module, enabled in quantizers:
            module.enabled = enabled
        for module, training in states:
            module.training = training
    for attention, names, calibrated in pending:
        for name, quantizer in zip(names, calibrated):
            setattr(attention, name, quantizer)


def prepare_clip_quantization(model, image_batches, tokens, weight_bits, activation_bits, *, token_wise,
                              quantize_image=True, quantize_text=True):
    """Prepare calibrated grids; blocks are enabled as reconstruction progresses."""
    image_batches = tuple(image_batches)
    scope = {"quantize_image": quantize_image, "quantize_text": quantize_text}
    _clip_quantization_transformers(model, **scope)
    if weight_bits == activation_bits:
        reparameterize_clip_layernorms(model, image_batches, tokens, activation_bits, **scope)
    wrap_clip_activation_sites(model, **scope)
    grids = calibrate_clip_linears(
        model, image_batches, tokens, weight_bits, activation_bits, token_wise=token_wise, **scope
    )
    if quantize_image:
        grids["visual.conv1.weight"] = calibrate_clip_patch(model, image_batches, weight_bits)
    calibrate_clip_attention_matmuls(
        model, image_batches, tokens, activation_bits, token_wise=token_wise, **scope
    )
    check_activation_quantizer_state(
        ((name, module) for name, module in model.named_modules()
         if isinstance(module, AffineActivationQuantizer)),
        phase="post_calibration",
    )
    _initialize_activation_scale_projection(model)
    for module in model.modules():
        if isinstance(module, AffineActivationQuantizer):
            module.enabled = False
    return grids


def reconstruct_clip_projection(
    model, teacher, encoder, image_batches, tokens, weight_grid, *, weight_bits,
    iterations, batch_size, learning_rate, regularization, beta_start, beta_end,
    warmup_fraction, normalize_loss=False, rounding_state=None,
    learn_activation_scales=True,
):
    """Adapt the released head KL reconstruction to CLIP's normalized embeddings."""
    if encoder not in ("image", "text"):
        raise ValueError("encoder must be image or text")
    activation_name = (
        "visual.projection_input_quantizer" if encoder == "image"
        else "text_projection_input_quantizer"
    )

    def normalize(features, *, phase="projection_reference_normalization", iteration=0, inputs=None):
        features = features.float()
        norms = features.norm(dim=-1, keepdim=True)
        check_reconstruction_finite(
            [("embedding", features), ("embedding norm", norms)],
            name=activation_name, phase=phase, iteration=iteration,
            inputs=features if inputs is None else inputs,
        )
        if (norms <= 0).any().item():
            reconstruction_failure(
                activation_name, phase=phase, iteration=iteration,
                inputs=features if inputs is None else inputs,
            )
            raise ValueError("CLIP projection produced a zero or non-finite embedding")
        return features / norms

    device = next(model.parameters()).device
    tokens = tokens.to(device)
    if encoder == "image":
        owner, quantizer_name, parameter_name = model.visual, "projection_input_quantizer", "proj"
        teacher_norm = teacher.visual.ln_post
    else:
        owner, quantizer_name, parameter_name = model, "text_projection_input_quantizer", "text_projection"
        teacher_norm = teacher.ln_final
    activation = getattr(owner, quantizer_name)
    if not isinstance(activation, AffineActivationQuantizer):
        raise ValueError("Projection activation has not been calibrated")
    weight = getattr(owner, parameter_name)
    rounder = LearnedWeightQuantizer(weight.transpose(0, 1), weight_bits, weight_grid).to(device)
    current_inputs, raw_inputs = [], []

    def capture_current(_module, inputs):
        current_inputs.append(inputs[0].detach().cpu())

    def capture_raw(_module, _inputs, output):
        if encoder == "text":
            output = output[torch.arange(output.shape[0], device=device), tokens.argmax(dim=-1)]
        raw_inputs.append(output.detach().cpu())

    current_handle = activation.register_forward_pre_hook(capture_current)
    raw_handle = teacher_norm.register_forward_hook(capture_raw)
    teacher_images = []
    try:
        with torch.no_grad():
            teacher_text = normalize(teacher.encode_text(tokens))
            if encoder == "text":
                model.encode_text(tokens)
            for images in image_batches:
                images = images.to(device)
                teacher_images.append(normalize(teacher.encode_image(images)).cpu())
                if encoder == "image":
                    model.encode_image(images)
    finally:
        current_handle.remove()
        raw_handle.remove()
    if not current_inputs or not raw_inputs or not teacher_images:
        raise ValueError("Projection reconstruction requires optimization inputs")
    raw_inputs = torch.cat(raw_inputs, dim=0)
    current_inputs = torch.cat(current_inputs, dim=0)
    teacher_images = torch.cat(teacher_images, dim=0)
    if current_inputs.shape != raw_inputs.shape:
        raise ValueError("Raw and quantized projection input shapes differ")
    teacher_scale = teacher.logit_scale.exp().detach().float()
    student_scale = model.logit_scale.exp().detach().float()
    activation.enabled = True
    activation.qdrop_enabled = True
    activation.scale.requires_grad_(learn_activation_scales)
    named_activations = [(activation_name, activation)]
    if not hasattr(model, "activation_scale_projection"):
        _initialize_activation_scale_projection(model)
    check_activation_quantizer_state(named_activations, phase="projection_initialization")
    weight_optimizer = torch.optim.Adam([rounder.alpha], lr=learning_rate)
    activation_optimizer = (
        torch.optim.Adam([activation.scale], lr=4e-5) if learn_activation_scales else None
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            activation_optimizer, T_max=iterations, eta_min=0.0
        ) if activation_optimizer is not None else None
    )
    initial_loss = None
    for step in range(iterations):
        count = teacher_images.shape[0]
        indices = torch.randperm(count)[:min(batch_size, count)]
        reference_images = teacher_images.index_select(0, indices).to(device)
        if encoder == "image":
            raw = raw_inputs.index_select(0, indices).to(device)
            quantized = current_inputs.index_select(0, indices).to(device)
        else:
            raw = raw_inputs.to(device)
            quantized = current_inputs.to(device)
        mixed = torch.where(torch.rand_like(quantized) < 0.5, quantized, raw)
        mixed = activation(mixed)
        projected = mixed @ rounder().transpose(0, 1).to(mixed.dtype)
        normalized = normalize(
            projected, phase="projection_embedding_normalization", iteration=step + 1,
            inputs=mixed,
        )
        if encoder == "image":
            student_logits = student_scale * normalized @ teacher_text.t()
        else:
            student_logits = student_scale * reference_images @ normalized.t()
        teacher_logits = teacher_scale * reference_images @ teacher_text.t()
        reconstruction = F.kl_div(
            F.log_softmax(student_logits, dim=-1), F.softmax(teacher_logits, dim=-1),
            reduction="batchmean",
        )
        check_reconstruction_finite(
            [("KL reconstruction loss", reconstruction)],
            name=activation_name, phase="projection_KL_normalization", iteration=step + 1,
            loss=reconstruction, inputs=mixed, weight_parameters=[rounder.alpha],
            activation_parameters=[activation.scale],
        )
        if normalize_loss:
            if initial_loss is None:
                initial_loss = reconstruction.detach()
                if initial_loss.item() <= 0:
                    reconstruction_failure(
                        activation_name, phase="projection_KL_normalization", iteration=step + 1,
                        loss=initial_loss, inputs=mixed,
                    )
                    raise ValueError("Projection KL normalization is invalid")
            reconstruction = reconstruction * (2 / initial_loss)
        loss = reconstruction
        progress = step / max(iterations - 1, 1)
        if progress >= warmup_fraction:
            decay = (progress - warmup_fraction) / (1 - warmup_fraction)
            beta = beta_start + (beta_end - beta_start) * decay
            rounding = rounder.rounding()
            loss = loss + regularization * (1 - (2 * rounding - 1).abs().pow(beta)).sum()
        check_reconstruction_finite(
            [("reconstruction loss", loss)],
            name=activation_name, phase="projection_loss", iteration=step + 1,
            loss=loss, inputs=mixed, weight_parameters=[rounder.alpha],
            activation_parameters=[activation.scale],
        )
        weight_optimizer.zero_grad(set_to_none=True)
        if activation_optimizer is not None:
            activation_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        check_activation_quantizer_state(
            named_activations, phase="projection_backward", iteration=step + 1,
            check_gradients=True,
            loss=loss, inputs=mixed, weight_parameters=[rounder.alpha],
        )
        weight_optimizer.step()
        if activation_optimizer is not None:
            activation_optimizer.step()
            project_activation_scales(
                model, named_activations, phase="projection_optimizer_step", iteration=step + 1,
                loss=loss, inputs=mixed, weight_parameters=[rounder.alpha],
            )
            scheduler.step()
    activation.qdrop_enabled = False
    with torch.no_grad():
        value = rounder(hard=True).transpose(0, 1).to(weight.dtype)
        check_reconstruction_finite(
            [("quantized weight", value)],
            name=activation_name, phase="projection_weight_materialization", iteration=iterations,
            loss=loss, inputs=mixed, weight_parameters=[rounder.alpha],
            activation_parameters=[activation.scale], gradients_available=True,
        )
        weight.copy_(value)
    setattr(owner, parameter_name + "_quantization_grid", WeightQuantizationGrid(
        weight_bits, rounder.scale.transpose(0, 1), rounder.zero_point.transpose(0, 1)
    ))
    if rounding_state is not None:
        rounding_state["visual.proj" if encoder == "image" else "text_projection"] = (
            rounder.export_rounding(transpose=True)
        )


def recalibrate_clip_activations(model, image_batches, tokens, weight_bits, activation_bits, *, token_wise):
    """Recalibrate after pruning without selecting or changing any weight grid."""
    image_batches = tuple(image_batches)
    if not image_batches:
        raise ValueError("At least one image calibration batch is required")
    conv = model.visual.conv1
    if not isinstance(conv, ActivationQuantizedConv2d):
        raise ValueError("CLIP patch convolution must already be quantized")
    maximum = None
    for batch in image_batches:
        if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0:
            raise ValueError("Expected non-empty image calibration batches")
        values = batch.detach().float().to(conv.weight.device)
        if not torch.isfinite(values).all().item():
            raise ValueError("Patch calibration images must be finite")
        batch_maximum = values.abs().amax()
        maximum = batch_maximum if maximum is None else torch.maximum(maximum, batch_maximum)
    scale = maximum.reshape(1, 1, 1, 1) / 127.5
    if (scale <= 0).any().item():
        raise ValueError("Patch calibration produced an invalid A8 scale")
    conv.input_quantizer = AffineActivationQuantizer(
        8, scale, scale.new_full(scale.shape, 128), learn_scale=True
    )
    calibrate_clip_linears(
        model, image_batches, tokens, weight_bits, activation_bits,
        token_wise=token_wise, fixed_weight=True,
    )
    calibrate_clip_attention_matmuls(
        model, image_batches, tokens, activation_bits, token_wise=token_wise,
    )
    return verify_clip_activation_quantization(model, activation_bits)


def _verify_unselected_clip_encoders(model, quantize_image, quantize_text):
    _clip_quantization_transformers(model, quantize_image, quantize_text)
    for name, module in model.named_modules():
        if not name:
            continue
        selected = quantize_image if name == "visual" or name.startswith("visual.") else quantize_text
        if not selected and isinstance(module, (
            AffineActivationQuantizer, WeightQuantizationGrid, ActivationQuantizedLinear,
            ActivationQuantizedConv2d, CLIPQuantizedAttention,
        )):
            raise ValueError(f"Unselected encoder contains a quantization module: {name}")


def verify_clip_activation_quantization(model, activation_bits, *,
                                       quantize_image=True, quantize_text=True):
    """Validate selected encoders and reject quantizers in unselected encoders."""
    if (isinstance(activation_bits, bool) or not isinstance(activation_bits, int)
            or not 2 <= activation_bits <= 16):
        raise ValueError("activation_bits must be an integer from 2 through 16")
    inventory = {}
    _verify_unselected_clip_encoders(model, quantize_image, quantize_text)

    def record(name, quantizer, expected_bits):
        if not isinstance(quantizer, AffineActivationQuantizer):
            raise ValueError(f"{name} has no calibrated activation quantizer")
        if quantizer.bits != expected_bits or quantizer.qdrop_enabled or not quantizer.enabled:
            raise ValueError(f"{name} has an unexpected bit width or inference mode")
        check_activation_quantizer_state([(name, quantizer)], phase="inference_verification")
        if not torch.isfinite(quantizer.zero_point).all().item():
            raise ValueError(f"{name} has an invalid activation zero point")
        inventory[name] = quantizer.bits

    if quantize_image:
        conv = model.visual.conv1
        if not isinstance(conv, ActivationQuantizedConv2d):
            raise ValueError("Image patch convolution has no activation quantizer")
        record("visual.conv1.input", conv.input_quantizer, 8)
        record("visual.proj.input", getattr(model.visual, "projection_input_quantizer", None), activation_bits)
    if quantize_text:
        record("text_projection.input", getattr(model, "text_projection_input_quantizer", None), activation_bits)
    for _encoder, prefix, transformer in _clip_quantization_transformers(
        model, quantize_image, quantize_text
    ):
        if not len(transformer.resblocks):
            raise ValueError(f"{prefix} has no transformer blocks")
        for index, block in enumerate(transformer.resblocks):
            name = f"{prefix}.resblocks.{index}"
            if not isinstance(block.attn, CLIPQuantizedAttention):
                raise ValueError(f"{name}.attn has no attention activation quantizers")
            for attribute in (
                "qkv_input_quantizer", "query_quantizer", "key_quantizer",
                "probability_quantizer", "value_quantizer", "projection_input_quantizer",
            ):
                record(f"{name}.attn.{attribute}", getattr(block.attn, attribute), activation_bits)
            for attribute in ("c_fc", "c_proj"):
                linear = getattr(block.mlp, attribute)
                if not isinstance(linear, ActivationQuantizedLinear):
                    raise ValueError(f"{name}.mlp.{attribute} has no activation quantizer")
                record(f"{name}.mlp.{attribute}.input", linear.input_quantizer, activation_bits)
    return inventory


@torch.no_grad()
def requantize_corp_projection_weights(model, weight_bits):
    """Requantize CORP-compensated projections on their saved weight grids."""
    updates = []
    for prefix, transformer in (
        ("visual.transformer", model.visual.transformer),
        ("transformer", model.transformer),
    ):
        for index, block in enumerate(transformer.resblocks):
            name = f"{prefix}.resblocks.{index}.mlp.c_proj"
            layer = block.mlp.c_proj
            grid = getattr(layer, "weight_quantization_grid", None)
            if not isinstance(grid, WeightQuantizationGrid) or grid.bits != weight_bits:
                raise ValueError(f"{name} has no compatible saved weight grid")
            value = grid.quantize(layer.weight)
            report = grid.verify(value)
            if not report["valid"]:
                raise ValueError(f"{name} cannot be represented on its saved weight grid")
            updates.append((name, layer, value, report))
    for _name, layer, value, _report in updates:
        layer.weight.copy_(value)
    return {name: report for name, _layer, _value, report in updates}


def verify_clip_weight_quantization(model, weight_bits, *, quantize_image=True, quantize_text=True):
    """Verify all requested CLIP weights against persisted quantization grids."""
    inventory = {}
    _verify_unselected_clip_encoders(model, quantize_image, quantize_text)

    def record(name, owner, parameter_name):
        weight = getattr(owner, parameter_name)
        grid = getattr(owner, parameter_name + "_quantization_grid", None)
        if not isinstance(grid, WeightQuantizationGrid) or grid.bits != weight_bits:
            raise ValueError(f"{name} has no compatible saved weight grid")
        result = grid.verify(weight)
        if not result["valid"]:
            raise ValueError(f"{name} contains values outside its {weight_bits}-bit grid: {result}")
        inventory[name] = result

    if quantize_image:
        record("visual.conv1.weight", model.visual.conv1, "weight")
        record("visual.proj", model.visual, "proj")
    if quantize_text:
        record("text_projection", model, "text_projection")
    for _encoder, prefix, transformer in _clip_quantization_transformers(
        model, quantize_image, quantize_text
    ):
        if not len(transformer.resblocks):
            raise ValueError(f"{prefix} has no transformer blocks")
        for index, block in enumerate(transformer.resblocks):
            name = f"{prefix}.resblocks.{index}"
            record(f"{name}.attn.in_proj_weight", block.attn, "in_proj_weight")
            record(f"{name}.attn.out_proj.weight", block.attn.out_proj, "weight")
            record(f"{name}.mlp.c_fc.weight", block.mlp.c_fc, "weight")
            record(f"{name}.mlp.c_proj.weight", block.mlp.c_proj, "weight")
    return inventory
