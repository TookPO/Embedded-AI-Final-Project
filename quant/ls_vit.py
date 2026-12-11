import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call

from clip.model import CLIP, ResidualAttentionBlock, Transformer, VisionTransformer
from quant.activation_quant import (
    AffineActivationQuantizer,
    LearnedWeightQuantizer,
    WeightQuantizationGrid,
    check_activation_quantizer_state,
    check_reconstruction_finite,
    prepare_clip_quantization,
    project_activation_scales,
    summarize_activation_scale_projection,
    reconstruct_clip_projection,
    temporary_reference_image_encoder,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)


# LS-ViT CVPR 2026 adaptation for OpenAI CLIP ViT.
_LSViTRounder = LearnedWeightQuantizer


def _batches(data, name):
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError("{} is required".format(name))
    else:
        batches = tuple(data)
    if not batches:
        raise ValueError("{} must contain at least one batch".format(name))
    if any(not isinstance(batch, torch.Tensor) or batch.ndim == 0 or batch.shape[0] == 0
           for batch in batches):
        raise ValueError("{} must contain non-empty tensor batches".format(name))
    return batches


def _clip_blocks(transformer, prefix):
    if not isinstance(transformer, Transformer) or not len(transformer.resblocks):
        raise ValueError("Expected an OpenAI CLIP transformer with residual blocks")
    blocks = []
    for index, block in enumerate(transformer.resblocks):
        if not isinstance(block, ResidualAttentionBlock):
            raise ValueError("Unsupported CLIP transformer block")
        if block.attn.in_proj_weight is None or not isinstance(block.attn.out_proj, nn.Linear):
            raise ValueError("Expected combined QKV and linear attention output weights")
        if not isinstance(block.mlp.c_fc, nn.Linear) or not isinstance(block.mlp.c_proj, nn.Linear):
            raise ValueError("Expected CLIP linear MLP projections")
        name = "{}.resblocks.{}".format(prefix, index)
        weights = {
            "attn.in_proj_weight": block.attn.in_proj_weight,
            "attn.out_proj.weight": block.attn.out_proj.weight,
            "mlp.c_fc.weight": block.mlp.c_fc.weight,
            "mlp.c_proj.weight": block.mlp.c_proj.weight,
        }
        blocks.append((name, block, weights))
    return blocks


def _capture_inputs(model, encoder, image_batches, tokens, block, sample_dim=1):
    captured = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = block.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            if encoder == "image":
                device = next(model.parameters()).device
                for images in image_batches:
                    model.encode_image(images.to(device))
            else:
                model.encode_text(tokens)
    finally:
        handle.remove()
    if not captured:
        raise ValueError("No validation activations captured for the selected CLIP block")
    return torch.cat(captured, dim=sample_dim)


def _block_outputs(block, inputs, device, batch_size, sample_dim=1):
    outputs = []
    with torch.no_grad():
        for start in range(0, inputs.shape[sample_dim], batch_size):
            x = inputs.narrow(
                sample_dim, start, min(batch_size, inputs.shape[sample_dim] - start)
            ).to(device)
            outputs.append(block(x).detach().cpu())
    return torch.cat(outputs, dim=sample_dim)


def _image_chunks(image_batches, batch_size):
    start = 0
    for images in image_batches:
        for offset in range(0, images.shape[0], batch_size):
            chunk = images[offset:offset + batch_size]
            yield chunk, start + offset
        start += images.shape[0]


def _weight_overrides(block_name, quantizers, hard=False, dtypes=None):
    values = {}
    for name, quantizer in quantizers.items():
        value = quantizer(hard=hard)
        if dtypes is not None:
            value = value.to(dtype=dtypes[name])
        values[block_name + "." + name] = value
    return values


def _collect_pairs(
    model,
    teacher,
    encoder,
    image_batches,
    tokens,
    block_name,
    block,
    targets,
    quantizers,
    batch_size,
    temperature,
    sample_dim=1,
):
    device = next(model.parameters()).device
    dtypes = {name: parameter.dtype for name, parameter in block.named_parameters()}
    deltas, gradients, sample_weights = [], [], []

    # Sweep validation data in memory-bounded batches for each block.
    for images, start in _image_chunks(image_batches, batch_size):
        images = images.to(device)
        with torch.no_grad():
            teacher_logits = teacher(images, tokens)[0]
            target_probability = F.softmax(teacher_logits / temperature, dim=-1)

        output_holder = []

        def capture_output(_module, _inputs, output):
            output.retain_grad()
            output_holder.append(output)

        handle = block.register_forward_hook(capture_output)
        try:
            model.zero_grad(set_to_none=True)
            overrides = _weight_overrides(block_name, quantizers, dtypes=dtypes)
            logits = functional_call(model, overrides, (images, tokens))[0]
            loss = F.kl_div(
                F.log_softmax(logits / temperature, dim=-1),
                target_probability,
                reduction="batchmean",
            )
            loss.backward()
            if len(output_holder) != 1 or output_holder[0].grad is None:
                raise RuntimeError("Could not capture the block-output KL gradient")
            output = output_holder[0].detach()
            gradient = output_holder[0].grad.detach()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

        if encoder == "image":
            count = images.shape[0]
            target = targets.narrow(sample_dim, start, count).to(device)
            deltas.append((output - target).movedim(sample_dim, 0).reshape(count, -1).cpu())
            gradients.append(gradient.movedim(sample_dim, 0).reshape(count, -1).cpu())
            sample_weights.append(torch.ones(count))
        else:
            target = targets.to(device)
            current_delta = (output - target).movedim(1, 0).reshape(tokens.shape[0], -1)
            current_gradient = gradient.movedim(1, 0).reshape(tokens.shape[0], -1)
            deltas.append(current_delta.cpu())
            gradients.append(current_gradient.cpu())
            sample_weights.append(torch.full((tokens.shape[0],), images.shape[0]))
    if not deltas:
        raise ValueError("No validation samples were used to estimate block gradients")
    return torch.cat(deltas, dim=0), torch.cat(gradients, dim=0), torch.cat(sample_weights)


def _fit_ls_hessian(deltas, gradients, eps, sample_weights=None):
    # Use absolute calibration pairs as in the released code to keep the fitted Hessian PSD.
    delta = deltas.abs().float()
    gradient = gradients.abs().float()
    if delta.ndim != 2 or gradient.shape != delta.shape or delta.shape[0] == 0:
        raise ValueError("LS-ViT requires matching non-empty [samples, features] pairs")
    if not torch.isfinite(delta).all().item() or not torch.isfinite(gradient).all().item():
        raise ValueError("LS-ViT calibration pairs must be finite")
    if sample_weights is None:
        sample_weights = torch.ones(delta.shape[0], device=delta.device)
    if (sample_weights.shape != (delta.shape[0],)
            or not torch.isfinite(sample_weights).all().item()
            or (sample_weights <= 0).any().item()):
        raise ValueError("LS-ViT sample weights must be finite and positive")
    weights = sample_weights.to(delta).reshape(-1, 1)
    weights = weights / weights.sum()

    # Eq. 13 fits the diagonal; Eq. 19 fits one shared rank-one factor.
    diagonal = (gradient * delta * weights).sum(dim=0, keepdim=True)
    diagonal_denominator = (delta.square() * weights).sum(dim=0, keepdim=True) + eps
    if (diagonal_denominator <= 0).any().item():
        raise ValueError("LS-ViT diagonal Hessian has a zero denominator")
    diagonal = diagonal / diagonal_denominator
    inner = (gradient * delta).sum(dim=1, keepdim=True)
    rank_one = (gradient * inner.clamp_min(0).sqrt() * weights).sum(dim=0, keepdim=True)
    rank_denominator = (inner * weights).sum().clamp_min(eps)
    if rank_denominator.item() <= 0:
        raise ValueError("LS-ViT rank-one Hessian has a zero denominator")
    rank_one = rank_one / rank_denominator
    return diagonal, rank_one


def _ls_reconstruction_loss(prediction, target, diagonal, rank_one):
    error = (prediction - target).abs().reshape(prediction.shape[0], -1).float()
    diagonal_loss = (error.square() * diagonal).sum(dim=1).mean()
    rank_one_loss = (error * rank_one).sum(dim=1).square().mean()
    return diagonal_loss, rank_one_loss


def _reconstruct_block(
    model,
    teacher,
    encoder,
    image_batches,
    tokens,
    block_name,
    block,
    weight_map,
    *,
    weight_bits,
    iterations,
    batch_size,
    learning_rate,
    regularization_weight,
    beta_start,
    beta_end,
    warmup_fraction,
    temperature,
    eps,
    weight_grids,
    sample_dim=1,
    rounding_state=None,
    learn_activation_scales=True,
):
    device = next(model.parameters()).device
    inputs = _capture_inputs(model, encoder, image_batches, tokens, block, sample_dim)
    teacher_block = teacher.get_submodule(block_name)
    teacher_inputs = _capture_inputs(teacher, encoder, image_batches, tokens, teacher_block, sample_dim)
    targets = _block_outputs(teacher_block, teacher_inputs, device, batch_size, sample_dim)
    sample_count = inputs.shape[sample_dim]
    quantizers = {
        name: _LSViTRounder(
            weight, weight_bits,
            None if weight_grids is None else weight_grids[block_name + "." + name],
        ).to(device)
        for name, weight in weight_map.items()
    }
    named_activations = [
        (f"{block_name}.{name}", module) for name, module in block.named_modules()
        if isinstance(module, AffineActivationQuantizer)
    ]
    activation_quantizers = [module for _, module in named_activations]
    check_activation_quantizer_state(named_activations, phase="LS-ViT/reconstruction_initialization")
    for quantizer in activation_quantizers:
        quantizer.scale.requires_grad_(learn_activation_scales)
        quantizer.enabled = True
        quantizer.qdrop_enabled = True
    pairs = _collect_pairs(
        model, teacher, encoder, image_batches, tokens, block_name, block,
        targets, quantizers, batch_size, temperature, sample_dim,
    )
    diagonal, rank_one = _fit_ls_hessian(pairs[0], pairs[1], eps, pairs[2])
    diagonal, rank_one = diagonal.to(device), rank_one.to(device)

    optimizer = torch.optim.Adam(
        [parameter for quantizer in quantizers.values() for parameter in quantizer.parameters()],
        lr=learning_rate,
    )
    activation_optimizer = (
        torch.optim.Adam([quantizer.scale for quantizer in activation_quantizers], lr=4e-5)
        if activation_quantizers and learn_activation_scales else None
    )
    activation_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(activation_optimizer, T_max=iterations, eta_min=0.0)
        if activation_optimizer is not None else None
    )
    dtypes = {name: parameter.dtype for name, parameter in block.named_parameters()}
    initial_diagonal = None
    initial_rank_one = None

    for step in range(iterations):
        indices = torch.randperm(sample_count)[:min(batch_size, sample_count)]
        x = inputs.index_select(sample_dim, indices).to(device)
        if activation_quantizers:
            raw_x = teacher_inputs.index_select(sample_dim, indices).to(device)
            x = torch.where(torch.rand_like(x) < 0.5, x, raw_x)
        target = targets.index_select(sample_dim, indices).to(device)
        overrides = _weight_overrides(block_name, quantizers, dtypes=dtypes)
        relative = {
            name[len(block_name) + 1:]: value
            for name, value in overrides.items()
        }
        prediction = functional_call(block, relative, (x,))
        diagonal_loss, rank_one_loss = _ls_reconstruction_loss(
            prediction.movedim(sample_dim, 0),
            target.movedim(sample_dim, 0),
            diagonal,
            rank_one,
        )
        check_reconstruction_finite(
            [("diagonal loss", diagonal_loss), ("rank-one loss", rank_one_loss)],
            name=block_name, phase="LS-ViT/loss_components", iteration=step + 1,
            loss=diagonal_loss + rank_one_loss, inputs=x,
            weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
            activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
        )
        if initial_diagonal is None:
            initial_diagonal = diagonal_loss.detach()
            initial_rank_one = rank_one_loss.detach()
            if initial_diagonal.item() == 0 or initial_rank_one.item() == 0:
                raise ValueError("LS-ViT Hessian normalization is zero")
        # Normalize both LS-ViT terms at initialization, as in the official loss.
        loss = diagonal_loss / initial_diagonal + rank_one_loss / initial_rank_one

        progress = step / max(iterations - 1, 1)
        if progress >= warmup_fraction:
            decay = (progress - warmup_fraction) / (1 - warmup_fraction)
            beta = beta_start + (beta_end - beta_start) * decay
            rounding_loss = loss.new_zeros(())
            for quantizer in quantizers.values():
                rounding = quantizer.rounding()
                rounding_loss = rounding_loss + (
                    1 - (2 * rounding - 1).abs().pow(beta)
                ).sum()
            loss = loss + regularization_weight * rounding_loss

        check_reconstruction_finite(
            [("reconstruction loss", loss)],
            name=block_name, phase="LS-ViT/reconstruction_loss", iteration=step + 1,
            loss=loss, inputs=x,
            weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
            activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
        )
        optimizer.zero_grad(set_to_none=True)
        if activation_optimizer is not None:
            activation_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        check_activation_quantizer_state(
            named_activations, phase="LS-ViT/backward", iteration=step + 1,
            check_gradients=True,
            loss=loss, inputs=x,
            weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
        )
        optimizer.step()
        if activation_optimizer is not None:
            activation_optimizer.step()
            project_activation_scales(
                model, named_activations, phase="LS-ViT/activation_optimizer_step", iteration=step + 1,
                loss=loss, inputs=x,
                weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
            )
            activation_scheduler.step()

    for quantizer in activation_quantizers:
        quantizer.qdrop_enabled = False
    with torch.no_grad():
        for name, quantizer in quantizers.items():
            parameter = dict(block.named_parameters())[name]
            value = quantizer(hard=True).to(dtype=parameter.dtype)
            check_reconstruction_finite(
                [("quantized weight", value)],
                name=f"{block_name}.{name}", phase="LS-ViT/weight_materialization",
                iteration=iterations, loss=loss, inputs=x,
                weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
                activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
                gradients_available=True,
            )
            parameter.copy_(value)
            if weight_grids is not None:
                parts = name.split(".")
                owner = block.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else block
                grid_shape = (parameter.shape[0],) + (1,) * (parameter.ndim - 1)
                setattr(owner, parts[-1] + "_quantization_grid", WeightQuantizationGrid(
                    weight_bits, quantizer.scale.reshape(grid_shape),
                    quantizer.zero_point.reshape(grid_shape),
                ))
            if rounding_state is not None:
                rounding_state[block_name + "." + name] = quantizer.export_rounding()


def _quantize_encoder(
    model,
    teacher,
    encoder,
    image_batches,
    tokens,
    *,
    weight_bits,
    iterations,
    batch_size,
    learning_rate,
    regularization_weight,
    beta_start,
    beta_end,
    warmup_fraction,
    temperature,
    eps,
    weight_grids,
):
    if encoder == "image":
        transformer = model.visual.transformer
        prefix = "visual.transformer"
    else:
        transformer = model.transformer
        prefix = "transformer"
    for block_name, block, weight_map in _clip_blocks(transformer, prefix):
        _reconstruct_block(
            model,
            teacher,
            encoder,
            image_batches,
            tokens,
            block_name,
            block,
            weight_map,
            weight_bits=weight_bits,
            iterations=iterations,
            batch_size=batch_size,
            learning_rate=learning_rate,
            regularization_weight=regularization_weight,
            beta_start=beta_start,
            beta_end=beta_end,
            warmup_fraction=warmup_fraction,
            temperature=temperature,
            eps=eps,
            weight_grids=weight_grids,
        )


def quantize_ls_vit(
    model,
    calibration_images,
    calibration_tokens,
    *,
    weight_bits=4,
    activation_bits=None,
    optimization_images=None,
    quantize_image=True,
    quantize_text=True,
    iterations=20000,
    batch_size=32,
    learning_rate=1e-3,
    regularization_weight=0.01,
    beta_start=20.0,
    beta_end=2.0,
    warmup_fraction=0.2,
    temperature=20.0,
    eps=0.0,
):
    # Optional W/A path uses validation-split calibration and optimization images.
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    integers = (weight_bits, iterations, batch_size)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integers):
        raise ValueError("weight_bits, iterations, and batch_size must be integers")
    if not 2 <= weight_bits <= 16 or iterations < 1 or batch_size < 1:
        raise ValueError("Invalid weight bit-width, iteration count, or batch size")
    if activation_bits is not None and (
        isinstance(activation_bits, bool) or not isinstance(activation_bits, int)
        or not 2 <= activation_bits <= 16
    ):
        raise ValueError("activation_bits must be None or an integer from 2 through 16")
    if activation_bits is not None and not (quantize_image or quantize_text):
        raise ValueError("W/A calibration requires at least one CLIP encoder")
    numeric = (learning_rate, regularization_weight, beta_start, beta_end,
               warmup_fraction, temperature, eps)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in numeric):
        raise ValueError("Optimization settings must be finite numbers")
    if (learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0
            or not 0 <= warmup_fraction < 1 or temperature <= 0 or eps < 0):
        raise ValueError("Invalid LS-ViT optimization settings")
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
    result = copy.deepcopy(model).eval()
    frozen_parameters = []
    if not quantize_text:
        for name, parameter in result.named_parameters():
            if not name.startswith("visual."):
                frozen_parameters.append((parameter, parameter.requires_grad))
                parameter.requires_grad_(False)
    if not quantize_image:
        for parameter in result.visual.parameters():
            frozen_parameters.append((parameter, parameter.requires_grad))
            parameter.requires_grad_(False)
    device = next(result.parameters()).device
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
    weight_grids = None
    if activation_bits is not None:
        weight_grids = prepare_clip_quantization(
            result, image_batches, tokens, weight_bits, activation_bits, token_wise=True,
            quantize_image=quantize_image, quantize_text=quantize_text,
        )
    options = dict(
        weight_bits=weight_bits,
        iterations=iterations,
        batch_size=batch_size,
        learning_rate=learning_rate,
        regularization_weight=regularization_weight,
        beta_start=beta_start,
        beta_end=beta_end,
        warmup_fraction=warmup_fraction,
        temperature=temperature,
        eps=eps,
        weight_grids=weight_grids,
    )

    def projection(encoder):
        name = "visual.proj" if encoder == "image" else "text_projection"
        reconstruct_clip_projection(
            result, teacher, encoder, optim_batches, tokens, weight_grids[name],
            weight_bits=weight_bits, iterations=iterations, batch_size=batch_size,
            learning_rate=learning_rate, regularization=regularization_weight,
            beta_start=beta_start, beta_end=beta_end, warmup_fraction=warmup_fraction,
        )

    if quantize_image:
        if weight_grids is not None:
            _reconstruct_block(
                result, teacher, "image", optim_batches, tokens, "visual.conv1",
                result.visual.conv1, {"weight": result.visual.conv1.weight},
                sample_dim=0, **options,
            )
        _quantize_encoder(result, teacher, "image", optim_batches, tokens, **options)
        if weight_grids is not None:
            projection("image")
    if quantize_text:
        if quantize_image:
            with temporary_reference_image_encoder(result, teacher):
                _quantize_encoder(result, teacher, "text", optim_batches, tokens, **options)
                if weight_grids is not None:
                    projection("text")
        else:
            _quantize_encoder(result, teacher, "text", optim_batches, tokens, **options)
            if weight_grids is not None:
                projection("text")
    if weight_grids is not None:
        scope = {"quantize_image": quantize_image, "quantize_text": quantize_text}
        verify_clip_activation_quantization(result, activation_bits, **scope)
        verify_clip_weight_quantization(result, weight_bits, **scope)
        summarize_activation_scale_projection(result, "LS-ViT")
    for parameter, requires_grad in frozen_parameters:
        parameter.requires_grad_(requires_grad)
    return result
