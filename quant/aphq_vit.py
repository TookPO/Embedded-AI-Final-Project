import copy
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call

from quant.activation_quant import (
    AffineActivationQuantizer,
    LearnedWeightQuantizer,
    WeightQuantizationGrid,
    check_activation_quantizer_state,
    check_reconstruction_finite,
    prepare_clip_quantization,
    project_activation_scales,
    reconstruction_failure,
    summarize_activation_scale_projection,
    reconstruct_clip_projection,
    temporary_reference_image_encoder,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)
from quant.fima_q import _block_targets, _capture_block_inputs, _clip_blocks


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

    chunks = getattr(downstream_loss, "chunks", None)
    gradients = []
    for sign in (1.0, -1.0):
        if chunks is None:
            perturbed = output.detach().requires_grad_(True)
            loss = downstream_loss(perturbed + sign * perturbation)
            if loss.ndim != 0:
                raise ValueError("downstream_loss must return a scalar tensor")
            gradient = torch.autograd.grad(loss, perturbed)[0]
            gradients.append(gradient.detach())
            continue
        # A sample-separable loss sum_b L_b(output[..., b, ...]) has an exact gradient equal to
        # the per-chunk gradients concatenated along sample_dim; freeing each graph bounds memory.
        parts = []
        for start, end, chunk_loss in chunks:
            perturbed = output.detach().narrow(sample_dim, start, end - start).clone().requires_grad_(True)
            loss = chunk_loss(perturbed + sign * perturbation)
            if loss.ndim != 0:
                raise ValueError("chunk losses must return scalar tensors")
            parts.append(torch.autograd.grad(loss, perturbed)[0].detach())
            del loss, perturbed
        gradient = torch.cat(parts, dim=sample_dim)
        if gradient.shape != output.shape:
            raise ValueError("downstream_loss chunks must cover every sample exactly once")
        gradients.append(gradient)
        del parts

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
    if positive.numel() == 0:
        raise ValueError("calibration activations must not be empty")
    if not torch.isfinite(positive).all().item():
        raise ValueError("calibration activations contain non-finite values")
    positive = positive[positive > 0]
    if positive.numel() == 0:
        # A zero upper bound is exact when calibration has no positive activations.
        return values.new_zeros(())
    positive = positive.float()
    # Linear-interpolated order statistics avoid torch.quantile's 2**24 size limit.
    position = percentile * (positive.numel() - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower = positive.kthvalue(lower_index + 1).values
    if lower_index == upper_index:
        return lower.to(values.dtype)
    upper = positive.kthvalue(upper_index + 1).values
    return torch.lerp(lower, upper, position - lower_index).to(values.dtype)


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
            rounded = torch.floor(normalized) + (alpha >= 0).to(normalized.dtype)
            destination.weight.copy_(
                (rounded.clamp(-qmax, qmax) * scale).to(destination.weight.dtype)
            )
    return result


def _batches(data: torch.Tensor | tuple[torch.Tensor, ...], name: str) -> tuple[torch.Tensor, ...]:
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError("{} is required".format(name))
    else:
        batches = tuple(data)
    if not batches or any(not isinstance(batch, torch.Tensor) or batch.ndim == 0
                          or batch.shape[0] == 0 for batch in batches):
        raise ValueError("{} must contain non-empty tensor batches".format(name))
    return batches


def _collect_clip_mlp_data(model, encoder, image_batches, tokens, block, batch_size):
    inputs = []

    def capture_input(_module, module_inputs):
        inputs.append(module_inputs[0].detach().cpu())

    handle = block.register_forward_pre_hook(capture_input)
    try:
        with torch.no_grad():
            if encoder == "image":
                device = next(model.parameters()).device
                for images in image_batches:
                    for start in range(0, images.shape[0], batch_size):
                        model.encode_image(images[start:start + batch_size].to(device))
            else:
                model.encode_text(tokens)
    finally:
        handle.remove()
    if not inputs:
        raise ValueError("No validation activations captured for the selected CLIP block")

    block_input = torch.cat(inputs, dim=1).to(next(model.parameters()).device)
    with torch.no_grad():
        residual = block_input + block.attention(block.ln_1(block_input))
        mlp_input = block.ln_2(residual)
        reference_output = block.mlp(mlp_input)
    return residual.detach(), mlp_input.detach(), reference_output.detach()


def _zero_shot_reference(model, image_batches, tokens, temperature, batch_size):
    device = next(model.parameters()).device
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=1, keepdim=True).clamp_min(1e-12)
        image_features = []
        for images in image_batches:
            for start in range(0, images.shape[0], batch_size):
                features = model.encode_image(images[start:start + batch_size].to(device))
                image_features.append(
                    features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
                )
        image_features = torch.cat(image_features, dim=0)
        logits = model.logit_scale.exp() * image_features @ text_features.t()
        probabilities = F.softmax(logits / temperature, dim=-1)
    return image_features.detach(), text_features.detach(), probabilities.detach()


def _continue_image_from_mlp(model, block_index, residual, mlp_output):
    x = residual + mlp_output
    for block in model.visual.transformer.resblocks[block_index + 1:]:
        x = block(x)
    x = x.permute(1, 0, 2)
    features = model.visual.ln_post(x[:, 0, :])
    if model.visual.proj is not None:
        features = features @ model.visual.proj
    return features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _continue_text_from_mlp(model, block_index, residual, mlp_output, tokens):
    x = residual + mlp_output
    for block in model.transformer.resblocks[block_index + 1:]:
        x = block(x)
    x = x.permute(1, 0, 2)
    x = model.ln_final(x).type(model.dtype)
    x = x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)]
    features = x @ model.text_projection
    return features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _aph_downstream_loss(
    model,
    encoder,
    block_index,
    residual,
    tokens,
    image_features,
    text_features,
    target_probabilities,
    temperature,
    batch_size,
):
    if encoder == "image":
        sample_count = residual.shape[1]

        def chunk_loss_for(start, end):
            def chunk_loss(chunk_output):
                # Same per-batch term (n_b / N) * KL_b as the full loss below; it depends
                # only on samples [start, end), so its gradient can be taken independently.
                replacement = chunk_output.to(dtype=residual.dtype)
                predicted_images = _continue_image_from_mlp(
                    model, block_index, residual[:, start:end], replacement
                )
                logits = model.logit_scale.exp() * predicted_images @ text_features.t()
                batch_loss = F.kl_div(
                    F.log_softmax(logits / temperature, dim=-1),
                    target_probabilities[start:end],
                    reduction="batchmean",
                )
                return batch_loss * (end - start) / sample_count
            return chunk_loss

        chunks = [
            (start, min(start + batch_size, sample_count),
             chunk_loss_for(start, min(start + batch_size, sample_count)))
            for start in range(0, sample_count, batch_size)
        ]

        def loss(mlp_output):
            weighted_loss = mlp_output.new_zeros(())
            for start, end, chunk_loss in chunks:
                weighted_loss = weighted_loss + chunk_loss(mlp_output[:, start:end])
            return weighted_loss

        # estimate_aph_weights uses these to backpropagate one batch graph at a time.
        loss.chunks = chunks
    else:
        def loss(mlp_output):
            replacement = mlp_output.to(dtype=residual.dtype)
            predicted_text = _continue_text_from_mlp(
                model, block_index, residual, replacement, tokens
            )
            logits = model.logit_scale.exp() * image_features @ predicted_text.t()
            return F.kl_div(
                F.log_softmax(logits / temperature, dim=-1),
                target_probabilities,
                reduction="batchmean",
            )
    return loss


def _process_aphq_encoder(
    result,
    teacher,
    encoder,
    image_batches,
    tokens,
    image_features,
    text_features,
    target_probabilities,
    *,
    weight_bits,
    iterations,
    batch_size,
    mlp_learning_rate,
    weight_learning_rate,
    regularization,
    beta_start,
    beta_end,
    rounding_warmup,
    activation_percentile,
    clamp_weight,
    temperature,
    aph_perturbation,
    reconstruct_only=False,
):
    transformer = result.visual.transformer if encoder == "image" else result.transformer
    for block_index, block in enumerate(transformer.resblocks):
        residual, mlp_inputs, reference_outputs = _collect_clip_mlp_data(
            result, encoder, image_batches, tokens, block, batch_size
        )
        downstream_loss = _aph_downstream_loss(
            teacher,
            encoder,
            block_index,
            residual,
            tokens,
            image_features,
            text_features,
            target_probabilities,
            temperature,
            batch_size,
        )

        peak = float(reference_outputs.detach().abs().max())
        representable_step = torch.finfo(reference_outputs.dtype).eps * max(peak, 1e-12)
        perturbation = max(aph_perturbation, representable_step)
        # Raise finite-difference epsilon to the activation precision for low-precision checkpoints.
        aph_weights = estimate_aph_weights(
            reference_outputs.float(),
            downstream_loss,
            sample_dim=1,
            perturbation=perturbation,
        )
        reconstructed = reconstruct_clip_mlp(
            block,
            mlp_inputs,
            reference_outputs,
            aph_weights,
            activation_percentile=activation_percentile,
            iterations=iterations,
            batch_size=batch_size,
            learning_rate=mlp_learning_rate,
            clamp_weight=clamp_weight,
        )
        if reconstruct_only:
            transformer.resblocks[block_index] = reconstructed
            continue
        with torch.no_grad():
            quantization_target = reconstructed.mlp(mlp_inputs)
        quantized = quantize_clip_mlp_weights(
            reconstructed,
            mlp_inputs,
            quantization_target,
            aph_weights,
            weight_bits=weight_bits,
            iterations=iterations,
            batch_size=batch_size,
            learning_rate=weight_learning_rate,
            regularization=regularization,
            beta_start=beta_start,
            beta_end=beta_end,
            rounding_warmup=rounding_warmup,
        )
        transformer.resblocks[block_index] = quantized


def _patch_aph_importance(teacher, image_batches, tokens, target_probabilities, temperature,
                          perturbation):
    device = next(teacher.parameters()).device
    sample_count = sum(batch.shape[0] for batch in image_batches)
    if sample_count != target_probabilities.shape[0]:
        raise ValueError("Patch Hessian images and reference probabilities do not match")
    gradients = []
    for sign in (1.0, -1.0):
        batches = []
        start = 0
        for images in image_batches:
            images = images.to(device)
            saved = []

            def perturb(_module, _inputs, output):
                result = output.detach().float().add(sign * perturbation).to(output.dtype)
                result = result.detach().requires_grad_(True)
                saved.append(result)
                return result

            handle = teacher.visual.conv1.register_forward_hook(perturb)
            try:
                logits = teacher(images, tokens)[0]
                count = images.shape[0]
                target = target_probabilities[start:start + count]
                loss = F.kl_div(
                    F.log_softmax(logits / temperature, dim=-1),
                    target, reduction="batchmean",
                ) * (count / sample_count)
                if len(saved) != 1:
                    raise RuntimeError("Could not capture the perturbed patch output")
                batches.append(torch.autograd.grad(loss, saved[0])[0].detach().cpu())
            finally:
                handle.remove()
            start += count
        gradients.append(torch.cat(batches, dim=0))
    importance = (gradients[0].float() - gradients[1].float()).abs().mean(dim=0, keepdim=True)
    if not torch.isfinite(importance).all().item():
        raise ValueError("Patch Hessian importance is non-finite")
    return importance.to(device)


def _reconstruct_aphq_quantized_block(
    model, teacher, encoder, image_batches, tokens, block_name, block, weight_map,
    image_features, text_features, target_probabilities, *, weight_grids,
    weight_bits, iterations, batch_size, weight_learning_rate, regularization,
    beta_start, beta_end, rounding_warmup, temperature, aph_perturbation,
    sample_dim=1,
):
    """Reconstruct one quantized block with APHQ's perturbation Hessian and QDrop."""
    device = next(model.parameters()).device
    inputs = _capture_block_inputs(model, encoder, image_batches, tokens, block, sample_dim)
    teacher_block = teacher.get_submodule(block_name)
    teacher_inputs = _capture_block_inputs(teacher, encoder, image_batches, tokens, teacher_block, sample_dim)
    targets = _block_targets(teacher_block, teacher_inputs, device, batch_size, sample_dim)
    peak = float(targets.abs().max())
    representable_step = torch.finfo(targets.dtype).eps * max(peak, 1e-12)
    perturbation = max(aph_perturbation, representable_step)
    if sample_dim == 0:
        importance = _patch_aph_importance(
            teacher, image_batches, tokens, target_probabilities, temperature, perturbation,
        )
    else:
        target_on_device = targets.to(device)
        block_index = int(block_name.rsplit(".", 1)[-1])
        downstream_loss = _aph_downstream_loss(
            teacher, encoder, block_index, torch.zeros_like(target_on_device), tokens,
            image_features, text_features, target_probabilities, temperature, batch_size,
        )
        importance = estimate_aph_weights(
            target_on_device.float(), downstream_loss, sample_dim=1,
            perturbation=perturbation, normalize=False,
        )
        del target_on_device

    weight_quantizers = {
        name: LearnedWeightQuantizer(
            weight, weight_bits, weight_grids[block_name + "." + name]
        ).to(device)
        for name, weight in weight_map.items()
    }
    named_activations = [
        (f"{block_name}.{name}", module) for name, module in block.named_modules()
        if isinstance(module, AffineActivationQuantizer)
    ]
    activation_quantizers = [module for _, module in named_activations]
    if not activation_quantizers:
        raise ValueError(f"{block_name} has no calibrated activation quantizers")
    for quantizer in activation_quantizers:
        quantizer.enabled = True
        quantizer.qdrop_enabled = True
        quantizer.scale.requires_grad_(True)
    weight_optimizer = torch.optim.Adam(
        [quantizer.alpha for quantizer in weight_quantizers.values()],
        lr=weight_learning_rate,
    )
    activation_optimizer = torch.optim.Adam(
        [quantizer.scale for quantizer in activation_quantizers], lr=4e-5,
    )
    activation_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        activation_optimizer, T_max=iterations, eta_min=0.0,
    )
    dtypes = {name: parameter.dtype for name, parameter in block.named_parameters()}
    sample_count = inputs.shape[sample_dim]
    initial_loss = None
    check_reconstruction_finite(
        [("importance", importance)],
        name=block_name, phase="APHQ-ViT/reconstruction_inputs", iteration=0,
        inputs=inputs,
    )
    for step in range(iterations):
        indices = torch.randperm(sample_count)[:min(batch_size, sample_count)]
        quantized_input = inputs.index_select(sample_dim, indices).to(device)
        raw_input = teacher_inputs.index_select(sample_dim, indices).to(device)
        mixed = torch.where(torch.rand_like(quantized_input) < 0.5, quantized_input, raw_input)
        target = targets.index_select(sample_dim, indices).to(device)
        overrides = {
            name: quantizer().to(dtype=dtypes[name])
            for name, quantizer in weight_quantizers.items()
        }
        prediction = functional_call(block, overrides, (mixed,))
        reconstruction = aph_weighted_loss(prediction.float(), target.float(), importance)
        check_reconstruction_finite(
            [("reconstruction loss", reconstruction)],
            name=block_name, phase="APHQ-ViT/reconstruction_normalization", iteration=step + 1,
            loss=reconstruction, inputs=mixed,
            weight_parameters=[quantizer.alpha for quantizer in weight_quantizers.values()],
            activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
        )
        if initial_loss is None:
            initial_loss = reconstruction.detach()
            if initial_loss.item() <= 0:
                reconstruction_failure(
                    block_name, phase="APHQ-ViT/reconstruction_normalization", iteration=step + 1,
                    loss=initial_loss, inputs=mixed,
                )
                raise ValueError(f"{block_name} APHQ reconstruction normalization is invalid")
        loss = reconstruction * (2 / initial_loss)
        progress = step / max(iterations - 1, 1)
        if progress >= rounding_warmup:
            decay = (progress - rounding_warmup) / (1 - rounding_warmup)
            beta = beta_start + (beta_end - beta_start) * decay
            for quantizer in weight_quantizers.values():
                rounding = quantizer.rounding()
                loss = loss + regularization * (1 - (2 * rounding - 1).abs().pow(beta)).sum()
        check_reconstruction_finite(
            [("reconstruction loss", loss)],
            name=block_name, phase="APHQ-ViT/reconstruction_loss", iteration=step + 1,
            loss=loss, inputs=mixed,
            weight_parameters=[quantizer.alpha for quantizer in weight_quantizers.values()],
            activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
        )
        weight_optimizer.zero_grad(set_to_none=True)
        activation_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        check_activation_quantizer_state(
            named_activations, phase="APHQ-ViT/backward", iteration=step + 1,
            check_gradients=True, loss=loss, inputs=mixed,
            weight_parameters=[quantizer.alpha for quantizer in weight_quantizers.values()],
        )
        weight_optimizer.step()
        activation_optimizer.step()
        project_activation_scales(
            model, named_activations, phase="APHQ-ViT/activation_optimizer_step", iteration=step + 1,
            loss=loss, inputs=mixed,
            weight_parameters=[quantizer.alpha for quantizer in weight_quantizers.values()],
        )
        activation_scheduler.step()
    for quantizer in activation_quantizers:
        quantizer.qdrop_enabled = False
    with torch.no_grad():
        for name, quantizer in weight_quantizers.items():
            parameter = dict(block.named_parameters())[name]
            value = quantizer(hard=True).to(dtype=parameter.dtype)
            check_reconstruction_finite(
                [("quantized weight", value)],
                name=f"{block_name}.{name}", phase="APHQ-ViT/weight_materialization",
                iteration=iterations, loss=loss, inputs=mixed,
                weight_parameters=[quantizer.alpha for quantizer in weight_quantizers.values()],
                activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
                gradients_available=True,
            )
            parameter.copy_(value)
            parts = name.split(".")
            owner = block.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else block
            grid_shape = (parameter.shape[0],) + (1,) * (parameter.ndim - 1)
            setattr(owner, parts[-1] + "_quantization_grid", WeightQuantizationGrid(
                weight_bits, quantizer.scale.reshape(grid_shape),
                quantizer.zero_point.reshape(grid_shape),
            ))


def quantize_aphq_vit(
    model: nn.Module,
    calibration_images: torch.Tensor | tuple[torch.Tensor, ...],
    calibration_tokens: torch.Tensor,
    *,
    weight_bits: int = 4,
    activation_bits: int | None = None,
    optimization_images: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    quantize_image: bool = True,
    quantize_text: bool = True,
    iterations: int = 20000,
    batch_size: int = 32,
    mlp_learning_rate: float = 4e-5,
    weight_learning_rate: float = 1e-3,
    regularization: float = 0.01,
    beta_start: float = 20.0,
    beta_end: float = 2.0,
    rounding_warmup: float = 0.2,
    activation_percentile: float = 0.99,
    clamp_weight: float = 2.0,
    temperature: float = 20.0,
    aph_perturbation: float = 1e-6,
) -> nn.Module:
    # W/A path: reconstruct MLPs, calibrate, then run QDrop block reconstruction.
    # Calibration/optimization images and class prompts must come from the validation split.
    from clip.model import CLIP, VisionTransformer

    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise TypeError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in (weight_bits, iterations, batch_size)):
        raise ValueError("weight_bits, iterations, and batch_size must be integers")
    if not 2 <= weight_bits <= 8 or iterations < 1 or batch_size < 1:
        raise ValueError("Invalid weight bit-width, iteration count, or batch size")
    if activation_bits is not None and (
        isinstance(activation_bits, bool) or not isinstance(activation_bits, int)
        or not 2 <= activation_bits <= 16
    ):
        raise ValueError("activation_bits must be None or an integer from 2 through 16")
    if activation_bits is not None and not (quantize_image and quantize_text):
        raise ValueError("W/A calibration requires both CLIP encoders")
    numeric = (
        mlp_learning_rate, weight_learning_rate, regularization, beta_start, beta_end,
        rounding_warmup, activation_percentile, clamp_weight, temperature, aph_perturbation,
    )
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in numeric):
        raise ValueError("Optimization settings must be finite numbers")
    if (mlp_learning_rate <= 0 or weight_learning_rate <= 0 or regularization < 0
            or beta_start <= 0 or beta_end <= 0 or not 0 <= rounding_warmup < 1
            or not 0 < activation_percentile < 1 or clamp_weight < 0
            or temperature <= 0 or aph_perturbation <= 0):
        raise ValueError("Invalid APHQ-ViT optimization settings")
    if not quantize_image and not quantize_text:
        return copy.deepcopy(model).eval()

    image_batches = _batches(calibration_images, "calibration_images")
    for images in image_batches:
        if (images.ndim != 4 or not images.is_floating_point()
                or not torch.isfinite(images).all().item()):
            raise ValueError("Calibration images must be finite floating-point NCHW tensors")
    if (not isinstance(calibration_tokens, torch.Tensor) or calibration_tokens.ndim != 2
            or calibration_tokens.shape[0] == 0):
        raise ValueError("calibration_tokens must be a non-empty [classes, context_length] tensor")
    if (calibration_tokens.shape[1] != model.context_length
            or calibration_tokens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Invalid CLIP token shape or dtype")
    if ((calibration_tokens < 0).any().item()
            or (calibration_tokens >= model.vocab_size).any().item()):
        raise ValueError("Token IDs are outside the CLIP vocabulary")
    optim_batches = _batches(
        calibration_images if optimization_images is None else optimization_images,
        "optimization_images",
    )
    for images in optim_batches:
        if (images.ndim != 4 or not images.is_floating_point()
                or not torch.isfinite(images).all().item()):
            raise ValueError("Optimization images must be finite floating-point NCHW tensors")

    teacher = copy.deepcopy(model).eval()
    teacher.requires_grad_(False)
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
    image_features, text_features, target_probabilities = _zero_shot_reference(
        teacher, optim_batches, tokens, temperature, batch_size
    )
    options = dict(
        weight_bits=weight_bits,
        iterations=iterations,
        batch_size=batch_size,
        mlp_learning_rate=mlp_learning_rate,
        weight_learning_rate=weight_learning_rate,
        regularization=regularization,
        beta_start=beta_start,
        beta_end=beta_end,
        rounding_warmup=rounding_warmup,
        activation_percentile=activation_percentile,
        clamp_weight=clamp_weight,
        temperature=temperature,
        aph_perturbation=aph_perturbation,
    )
    if activation_bits is not None:
        for encoder in ("image", "text"):
            _process_aphq_encoder(
                result, teacher, encoder, optim_batches, tokens, image_features,
                text_features, target_probabilities, reconstruct_only=True, **options,
            )
        grids = prepare_clip_quantization(
            result, image_batches, tokens, weight_bits, activation_bits, token_wise=False,
        )
        block_options = dict(
            weight_grids=grids, weight_bits=weight_bits, iterations=iterations,
            batch_size=batch_size, weight_learning_rate=weight_learning_rate,
            regularization=regularization, beta_start=beta_start, beta_end=beta_end,
            rounding_warmup=rounding_warmup, temperature=temperature,
            aph_perturbation=aph_perturbation,
        )
        _reconstruct_aphq_quantized_block(
            result, teacher, "image", optim_batches, tokens, "visual.conv1",
            result.visual.conv1, {"weight": result.visual.conv1.weight},
            image_features, text_features, target_probabilities,
            sample_dim=0, **block_options,
        )
        for name, block, weights in _clip_blocks(result.visual.transformer, "visual.transformer"):
            _reconstruct_aphq_quantized_block(
                result, teacher, "image", optim_batches, tokens, name, block, weights,
                image_features, text_features, target_probabilities, **block_options,
            )
        projection_options = dict(
            weight_bits=weight_bits, iterations=iterations, batch_size=batch_size,
            learning_rate=weight_learning_rate, regularization=regularization,
            beta_start=beta_start, beta_end=beta_end, warmup_fraction=rounding_warmup,
            normalize_loss=True,
        )
        reconstruct_clip_projection(
            result, teacher, "image", optim_batches, tokens, grids["visual.proj"],
            **projection_options,
        )
        with temporary_reference_image_encoder(result, teacher):
            for name, block, weights in _clip_blocks(result.transformer, "transformer"):
                _reconstruct_aphq_quantized_block(
                    result, teacher, "text", optim_batches, tokens, name, block, weights,
                    image_features, text_features, target_probabilities, **block_options,
                )
            reconstruct_clip_projection(
                result, teacher, "text", optim_batches, tokens, grids["text_projection"],
                **projection_options,
            )
        verify_clip_activation_quantization(result, activation_bits)
        verify_clip_weight_quantization(result, weight_bits)
        summarize_activation_scale_projection(result, "APHQ-ViT")
        return result
    if quantize_image:
        _process_aphq_encoder(
            result,
            teacher,
            "image",
            optim_batches,
            tokens,
            image_features,
            text_features,
            target_probabilities,
            **options,
        )
    if quantize_text:
        _process_aphq_encoder(
            result,
            teacher,
            "text",
            optim_batches,
            tokens,
            image_features,
            text_features,
            target_probabilities,
            **options,
        )
    return result
