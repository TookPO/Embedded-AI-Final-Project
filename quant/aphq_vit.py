import copy
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def estimate_aph_weights(
    output: torch.Tensor,
    downstream_loss: Callable[[torch.Tensor], torch.Tensor],
    *,
    sample_dim: int = 0,
    perturbation: float = 1e-6,
    normalize: bool = True,
) -> torch.Tensor:
    # Estimate APH importance from finite-differenced downstream gradients.
    if output.ndim < 2:
        raise ValueError("output must include a sample dimension and features")
    if output.dtype not in (torch.float32, torch.float64):
        raise TypeError("APH finite differences require float32 or float64 outputs")
    if not 0 <= sample_dim < output.ndim:
        raise ValueError("sample_dim is outside the output dimensions")
    if perturbation <= 0:
        raise ValueError("perturbation must be positive")

    gradients = []
    for sign in (1.0, -1.0):
        perturbed = output.detach().requires_grad_(True)
        loss = downstream_loss(perturbed + sign * perturbation)
        if loss.ndim != 0:
            raise ValueError("downstream_loss must return a scalar tensor")
        gradient = torch.autograd.grad(loss, perturbed)[0]
        gradients.append(gradient.detach())

    importance = (gradients[0] - gradients[1]).abs() / (2.0 * perturbation)
    importance = importance.mean(dim=sample_dim, keepdim=True)
    if normalize:
        rms = importance.square().mean().sqrt()
        if torch.isfinite(rms) and rms > 0:
            importance = importance / rms
    return importance


def aph_weighted_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    importance: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if not torch.isfinite(importance).all() or torch.any(importance < 0):
        raise ValueError("importance weights must be finite and non-negative")
    try:
        torch.broadcast_shapes(prediction.shape, importance.shape)
    except RuntimeError as error:
        raise ValueError("importance must be broadcastable to prediction") from error
    return ((prediction - target).square() * importance).mean()


def _validate_clip_mlp_block(block: nn.Module) -> None:
    required = ("c_fc", "gelu", "c_proj")
    if not hasattr(block, "mlp") or any(not hasattr(block.mlp, name) for name in required):
        raise TypeError("block must be an OpenAI CLIP ResidualAttentionBlock")
    if not isinstance(block.mlp.c_fc, nn.Linear) or not isinstance(block.mlp.c_proj, nn.Linear):
        raise TypeError("CLIP MLP projections must be nn.Linear modules")
    if not isinstance(block.mlp.gelu, nn.Module):
        raise TypeError("CLIP MLP must expose its activation as mlp.gelu")


def _positive_percentile(values: torch.Tensor, percentile: float) -> torch.Tensor:
    positive = values.detach().reshape(-1)
    positive = positive[positive > 0]
    if positive.numel() == 0:
        raise ValueError("calibration activations contain no positive values")
    return torch.quantile(positive.float(), percentile).to(values.dtype)


def reconstruct_clip_mlp(
    block: nn.Module,
    mlp_inputs: torch.Tensor,
    reference_outputs: torch.Tensor,
    aph_weights: torch.Tensor,
    *,
    activation_percentile: float = 0.99,
    iterations: int = 20000,
    batch_size: int = 32,
    learning_rate: float = 4e-5,
    clamp_weight: float = 2.0,
) -> nn.Module:
    # Reconstruct CLIP's sequence-first MLP after replacing QuickGELU with ReLU.
    # Inputs are post-ln_2 validation activations; attention quantization is omitted.
    _validate_clip_mlp_block(block)
    if mlp_inputs.ndim != 3 or reference_outputs.shape != mlp_inputs.shape:
        raise ValueError("MLP inputs and reference outputs must be matching [S, N, C] tensors")
    if mlp_inputs.shape[1] == 0:
        raise ValueError("calibration inputs must contain at least one sample")
    if iterations < 1 or batch_size < 1 or learning_rate <= 0 or clamp_weight < 0:
        raise ValueError("iterations, batch_size, learning_rate, and clamp_weight are invalid")
    if not 0 < activation_percentile < 1:
        raise ValueError("activation_percentile must be between 0 and 1")
    if mlp_inputs.device != reference_outputs.device:
        raise ValueError("MLP inputs and reference outputs must be on the same device")
    if mlp_inputs.device != block.mlp.c_fc.weight.device:
        raise ValueError("calibration tensors and CLIP block must be on the same device")

    result = copy.deepcopy(block)
    result.mlp.gelu = nn.ReLU()
    fc1 = copy.deepcopy(block.mlp.c_fc).float()
    fc2 = copy.deepcopy(block.mlp.c_proj).float()
    inputs = mlp_inputs.detach().float()
    target = reference_outputs.detach().float()
    original_hidden = block.mlp.gelu(fc1(inputs))
    upper_bound = _positive_percentile(original_hidden, activation_percentile)
    importance = aph_weights.detach().to(device=target.device, dtype=torch.float32)
    try:
        torch.broadcast_shapes(target.shape, importance.shape)
    except RuntimeError as error:
        raise ValueError("APH weights must be broadcastable to MLP outputs") from error
    if not torch.isfinite(importance).all() or torch.any(importance < 0):
        raise ValueError("APH weights must be finite and non-negative")

    optimizer = torch.optim.Adam(
        list(fc1.parameters()) + list(fc2.parameters()),
        lr=learning_rate,
    )
    sample_count = inputs.shape[1]

    for _ in range(iterations):
        indices = torch.randperm(sample_count, device=inputs.device)[: min(batch_size, sample_count)]
        x = inputs.index_select(1, indices)
        y = target.index_select(1, indices)
        h = importance if importance.shape[1] == 1 else importance.index_select(1, indices)

        hidden = fc1(x).relu()
        direct = fc2(hidden)
        clamped = fc2(hidden.clamp(max=upper_bound))
        loss = aph_weighted_loss(direct, y, h)
        loss = loss + clamp_weight * aph_weighted_loss(clamped, y, h)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        result.mlp.c_fc.weight.copy_(fc1.weight.to(result.mlp.c_fc.weight.dtype))
        if fc1.bias is not None:
            result.mlp.c_fc.bias.copy_(fc1.bias.to(result.mlp.c_fc.bias.dtype))
        result.mlp.c_proj.weight.copy_(fc2.weight.to(result.mlp.c_proj.weight.dtype))
        if fc2.bias is not None:
            result.mlp.c_proj.bias.copy_(fc2.bias.to(result.mlp.c_proj.bias.dtype))
    return result


def _symmetric_channel_scale(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    if not 2 <= bits <= 8:
        raise ValueError("weight_bits must be between 2 and 8")
    qmax = 2 ** (bits - 1) - 1
    scale = weight.detach().abs().amax(dim=1, keepdim=True) / qmax
    scale = scale.clamp_min(torch.finfo(weight.dtype).eps)
    return scale, qmax


def _soft_rounding(weight: torch.Tensor, scale: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    floor = torch.floor(weight / scale)
    soft = torch.sigmoid(alpha) * 1.2 - 0.1
    return floor + soft.clamp(0, 1)


def quantize_clip_mlp_weights(
    block: nn.Module,
    mlp_inputs: torch.Tensor,
    reference_outputs: torch.Tensor,
    aph_weights: torch.Tensor,
    *,
    weight_bits: int = 4,
    iterations: int = 20000,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    regularization: float = 0.01,
    beta_start: float = 20.0,
    beta_end: float = 2.0,
    rounding_warmup: float = 0.2,
) -> nn.Module:
    # Apply APH-optimized, per-output-channel weight rounding to c_fc and c_proj.
    # Activations and attention projections stay full precision; QDrop is omitted.
    _validate_clip_mlp_block(block)
    if mlp_inputs.ndim != 3 or reference_outputs.shape != mlp_inputs.shape:
        raise ValueError("MLP inputs and reference outputs must be matching [S, N, C] tensors")
    if mlp_inputs.device != reference_outputs.device or mlp_inputs.device != block.mlp.c_fc.weight.device:
        raise ValueError("calibration tensors and CLIP block must be on the same device")
    if not 2 <= weight_bits <= 8:
        raise ValueError("weight_bits must be between 2 and 8")
    if iterations < 1 or batch_size < 1 or learning_rate <= 0 or regularization < 0:
        raise ValueError("iterations, batch_size, learning_rate, and regularization are invalid")
    if beta_start <= 0 or beta_end <= 0 or not 0 <= rounding_warmup < 1:
        raise ValueError("beta values must be positive and rounding_warmup must be in [0, 1)")

    result = copy.deepcopy(block)
    modules = (
        copy.deepcopy(result.mlp.c_fc).float(),
        copy.deepcopy(result.mlp.c_proj).float(),
    )
    scales, alphas = [], []
    for linear in modules:
        scale, qmax = _symmetric_channel_scale(linear.weight, weight_bits)
        normalized = linear.weight.detach() / scale
        fraction = normalized - torch.floor(normalized)
        soft_target = ((fraction + 0.1) / 1.2).clamp(1e-6, 1 - 1e-6)
        alpha = nn.Parameter(torch.logit(soft_target))
        scales.append((scale, qmax))
        alphas.append(alpha)

    inputs, target = mlp_inputs.detach().float(), reference_outputs.detach().float()
    importance = aph_weights.detach().to(device=target.device, dtype=torch.float32)
    try:
        torch.broadcast_shapes(target.shape, importance.shape)
    except RuntimeError as error:
        raise ValueError("APH weights must be broadcastable to MLP outputs") from error
    if not torch.isfinite(importance).all() or torch.any(importance < 0):
        raise ValueError("APH weights must be finite and non-negative")

    optimizer = torch.optim.Adam(alphas, lr=learning_rate)
    sample_count = inputs.shape[1]
    initial_reconstruction_loss = None
    for step in range(iterations):
        progress = step / max(iterations - 1, 1)
        decay = max(0.0, (progress - rounding_warmup) / (1.0 - rounding_warmup))
        beta = beta_start + (beta_end - beta_start) * decay
        indices = torch.randperm(sample_count, device=inputs.device)[: min(batch_size, sample_count)]
        x = inputs.index_select(1, indices)
        y = target.index_select(1, indices)
        h = importance if importance.shape[1] == 1 else importance.index_select(1, indices)

        quantized_weights = []
        rounding_penalty = x.new_zeros(())
        for linear, (scale, qmax), alpha in zip(modules, scales, alphas):
            scale = scale.to(device=x.device, dtype=linear.weight.dtype)
            alpha = alpha.to(device=x.device, dtype=linear.weight.dtype)
            rounded = _soft_rounding(linear.weight, scale, alpha)
            quantized_weights.append(rounded.clamp(-qmax, qmax) * scale)
            soft = (torch.sigmoid(alpha) * 1.2 - 0.1).clamp(0, 1)
            rounding_penalty = rounding_penalty + (1 - (2 * soft - 1).abs().pow(beta)).sum()

        hidden = F.linear(x, quantized_weights[0], modules[0].bias)
        hidden = result.mlp.gelu(hidden)
        prediction = F.linear(hidden, quantized_weights[1], modules[1].bias)
        reconstruction_loss = aph_weighted_loss(prediction, y, h)
        if initial_reconstruction_loss is None:
            initial_reconstruction_loss = reconstruction_loss.detach().clamp_min(
                torch.finfo(reconstruction_loss.dtype).eps
            )
        loss = 2 * reconstruction_loss / initial_reconstruction_loss
        loss = loss + regularization * rounding_penalty

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        for linear, (scale, qmax), alpha, destination in zip(
            modules, scales, alphas, (result.mlp.c_fc, result.mlp.c_proj)
        ):
            scale = scale.to(device=linear.weight.device, dtype=linear.weight.dtype)
            normalized = linear.weight / scale
            rounded = torch.floor(normalized) + (normalized - torch.floor(normalized) >= 0.5)
            destination.weight.copy_(
                (rounded.clamp(-qmax, qmax) * scale).to(destination.weight.dtype)
            )
    return result
