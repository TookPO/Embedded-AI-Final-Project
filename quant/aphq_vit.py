import copy
import math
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


def quantize_aphq_vit(
    model: nn.Module,
    calibration_images: torch.Tensor | tuple[torch.Tensor, ...],
    calibration_tokens: torch.Tensor,
    *,
    weight_bits: int = 4,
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
    # Apply APH-weighted ReLU reconstruction and learned weight rounding to CLIP ViT MLPs.
    # Calibration images and class prompts must come from the validation split.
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

    teacher = copy.deepcopy(model).eval()
    teacher.requires_grad_(False)
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
    image_features, text_features, target_probabilities = _zero_shot_reference(
        teacher, image_batches, tokens, temperature, batch_size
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
    if quantize_image:
        _process_aphq_encoder(
            result,
            teacher,
            "image",
            image_batches,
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
            image_batches,
            tokens,
            image_features,
            text_features,
            target_probabilities,
            **options,
        )
    return result
