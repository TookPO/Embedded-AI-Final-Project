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


_FIMAQuantizer = LearnedWeightQuantizer


def _dplr_fim_components(
    prediction,
    target,
    reference_deltas,
    reference_gradients,
    *,
    damping=1e-6,
    eps=1e-8,
):
    # Legacy paper-equation variant; the released loss is implemented below.
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError("Prediction and target must have matching [samples, ...] shapes")
    if reference_deltas.ndim != 2 or reference_gradients.shape != reference_deltas.shape:
        raise ValueError("Reference deltas and gradients must be matching [rank, features] matrices")
    if isinstance(damping, bool) or not isinstance(damping, (int, float)) or damping <= 0:
        raise ValueError("damping must be positive")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or eps <= 0:
        raise ValueError("eps must be positive")

    errors = (prediction - target).reshape(prediction.shape[0], -1).float()
    deltas = reference_deltas.reshape(reference_deltas.shape[0], -1).to(errors)
    gradients = reference_gradients.reshape(reference_gradients.shape[0], -1).to(errors)
    if errors.shape[1] != deltas.shape[1]:
        raise ValueError("Reference feature width does not match the block output")
    if not torch.isfinite(errors).all().item() or not torch.isfinite(deltas).all().item():
        raise ValueError("FIMA-Q inputs must be finite")
    if not torch.isfinite(gradients).all().item():
        raise ValueError("FIMA-Q gradients must be finite")

    gram = deltas @ deltas.transpose(0, 1)
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    inverse = torch.linalg.pinv(gram + damping * identity, hermitian=True)
    left = errors @ gradients.transpose(0, 1)
    right = errors @ deltas.transpose(0, 1)
    rank_loss = ((left @ inverse) * right).sum(dim=1).mean().clamp_min(0)

    safe_deltas = torch.where(
        deltas.abs() < eps,
        torch.where(deltas < 0, -eps, eps),
        deltas,
    )
    diagonal_fim = (gradients / safe_deltas).mean(dim=0).clamp_min(0)
    diagonal_loss = (errors.square() * diagonal_fim.unsqueeze(0)).sum(dim=1).mean()
    return rank_loss, diagonal_loss


def dplr_fim_loss(
    prediction,
    target,
    reference_deltas,
    reference_gradients,
    *,
    rank_weight=0.5,
    damping=1e-6,
    eps=1e-8,
):
    if isinstance(rank_weight, bool) or not isinstance(rank_weight, (int, float)) or not 0 <= rank_weight <= 1:
        raise ValueError("rank_weight must be between zero and one")
    rank_loss, diagonal_loss = _dplr_fim_components(
        prediction,
        target,
        reference_deltas,
        reference_gradients,
        damping=damping,
        eps=eps,
    )
    return rank_weight * rank_loss + (1 - rank_weight) * diagonal_loss


def _official_dplr_fim_components(
    prediction, target, reference_deltas, reference_gradients, *, damping=0.0,
    failure_context=None,
):
    """Compute the released FIMA-Q DPLR and diagonal reconstruction terms."""
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError("Prediction and target must have matching [samples, ...] shapes")
    if reference_deltas.ndim != 2 or reference_gradients.shape != reference_deltas.shape:
        raise ValueError("Reference deltas and gradients must be matching [rank, features] matrices")
    errors = (prediction - target).abs().reshape(prediction.shape[0], -1).float()
    deltas = reference_deltas.to(errors)
    gradients = reference_gradients.to(errors).abs()
    if errors.shape[1] != deltas.shape[1] or deltas.shape[0] == 0:
        raise ValueError("Fisher basis dimensions do not match the block output")
    context = failure_context if failure_context is not None else {
        "name": "FIMA-Q", "phase": "FIMA-Q/loss_components", "iteration": None,
        "inputs": prediction,
    }
    check_reconstruction_finite(
        [("prediction error", errors), ("Fisher delta", deltas), ("Fisher gradient", gradients)],
        **context,
    )
    # Released implementation: A = |prediction-target| @ |grad|^T, B = delta @ delta^T.
    gram = deltas @ deltas.transpose(0, 1)
    if damping:
        gram = gram + damping * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    inverse = torch.linalg.inv(gram)
    projection = errors @ gradients.transpose(0, 1)
    low_rank = ((projection @ inverse) * projection).sum(dim=-1).mean()
    diagonal = (errors.square() * gradients.mean(dim=0)).mean()
    check_reconstruction_finite(
        [("rank loss", low_rank), ("diagonal loss", diagonal)],
        loss=low_rank + diagonal, **context,
    )
    return low_rank, diagonal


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


def _capture_block_inputs(model, encoder, image_batches, tokens, block, sample_dim=1):
    captured = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = block.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            if encoder == "image":
                for images in image_batches:
                    model.encode_image(images.to(next(model.parameters()).device))
            else:
                model.encode_text(tokens)
    finally:
        handle.remove()
    if not captured:
        raise ValueError("No validation activations captured for the selected CLIP block")
    return torch.cat(captured, dim=sample_dim)


def _block_targets(block, inputs, device, batch_size, sample_dim=1):
    outputs = []
    with torch.no_grad():
        for start in range(0, inputs.shape[sample_dim], batch_size):
            x = inputs.narrow(
                sample_dim, start, min(batch_size, inputs.shape[sample_dim] - start)
            ).to(device)
            outputs.append(block(x).detach().cpu())
    return torch.cat(outputs, dim=sample_dim)


def _select_image(image_batches, index):
    for batch in image_batches:
        if index < batch.shape[0]:
            return batch[index:index + 1]
        index -= batch.shape[0]
    raise IndexError("Calibration image index is out of range")


def _select_image_batch(image_batches, start, count):
    total = sum(batch.shape[0] for batch in image_batches)
    if not 0 <= start < total or not 1 <= count <= total:
        raise IndexError("Invalid calibration image batch range")
    return torch.cat(
        [_select_image(image_batches, (start + offset) % total) for offset in range(count)],
        dim=0,
    )


def _quantized_parameters(block_name, quantizers, hard=False, dtype_by_name=None):
    values = {}
    for relative_name, quantizer in quantizers.items():
        value = quantizer(hard=hard)
        if dtype_by_name is not None:
            value = value.to(dtype=dtype_by_name[relative_name])
        values[block_name + "." + relative_name] = value
    return values


def _fisher_basis_sample(
    model,
    teacher,
    encoder,
    image_batches,
    tokens,
    block_name,
    block,
    targets,
    quantizers,
    basis_batch_size,
    temperature,
    sample_dim=1,
):
    device = next(model.parameters()).device
    image_count = sum(batch.shape[0] for batch in image_batches)
    delta_sum = None
    gradient_sum = None
    for start in range(0, image_count, basis_batch_size):
        count = min(basis_batch_size, image_count - start)
        image = _select_image_batch(image_batches, start, count).to(device)
        target_block_output = (
            targets.narrow(sample_dim, start, count).to(device)
            if encoder == "image" else targets.to(device)
        )
        with torch.no_grad():
            teacher_logits = teacher(image, tokens)[0]
            target_probability = F.softmax(teacher_logits / temperature, dim=-1)
        output_holder = []

        def capture_output(_module, _inputs, output):
            output.retain_grad()
            output_holder.append(output)

        handle = block.register_forward_hook(capture_output)
        try:
            model.zero_grad(set_to_none=True)
            overrides = _quantized_parameters(
                block_name,
                quantizers,
                hard=False,
                dtype_by_name={name: parameter.dtype for name, parameter in block.named_parameters()},
            )
            logits = functional_call(model, overrides, (image, tokens))[0]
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
            output_count = output.shape[sample_dim]
            delta = (output - target_block_output).abs().movedim(sample_dim, 0).reshape(output_count, -1)
            gradient = gradient.abs().movedim(sample_dim, 0).reshape(output_count, -1)
            factor = 1 if encoder == "image" else count / output_count
            batch_delta = delta.sum(dim=0).cpu() * factor
            batch_gradient = gradient.sum(dim=0).cpu() * factor
            delta_sum = batch_delta if delta_sum is None else delta_sum + batch_delta
            gradient_sum = batch_gradient if gradient_sum is None else gradient_sum + batch_gradient
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)
    if delta_sum is None or gradient_sum is None:
        raise ValueError("At least one optimization image is required")
    return delta_sum / image_count, gradient_sum / image_count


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
    rank,
    fisher_update_interval,
    rank_weight,
    temperature,
    damping,
    weight_grids,
    sample_dim=1,
):
    device = next(model.parameters()).device
    inputs = _capture_block_inputs(model, encoder, image_batches, tokens, block, sample_dim)
    teacher_block = teacher.get_submodule(block_name)
    teacher_inputs = _capture_block_inputs(teacher, encoder, image_batches, tokens, teacher_block, sample_dim)
    targets = _block_targets(teacher_block, teacher_inputs, device, batch_size, sample_dim)
    sample_count = inputs.shape[sample_dim]
    basis_batch_size = batch_size
    basis_limit = rank
    if basis_limit < 1:
        raise ValueError("At least one validation calibration sample is required")
    quantizers = {
        name: _FIMAQuantizer(
            weight, weight_bits,
            None if weight_grids is None else weight_grids[block_name + "." + name],
        ).to(device)
        for name, weight in weight_map.items()
    }
    optimizer = torch.optim.Adam(
        [parameter for quantizer in quantizers.values() for parameter in quantizer.parameters()],
        lr=learning_rate,
    )
    named_activations = [
        (f"{block_name}.{name}", module) for name, module in block.named_modules()
        if isinstance(module, AffineActivationQuantizer)
    ]
    activation_quantizers = [module for _, module in named_activations]
    check_activation_quantizer_state(named_activations, phase="FIMA-Q/reconstruction_initialization")
    for quantizer in activation_quantizers:
        quantizer.scale.requires_grad_(True)
        quantizer.enabled = True
        quantizer.qdrop_enabled = True
    activation_optimizer = (
        torch.optim.Adam([quantizer.scale for quantizer in activation_quantizers], lr=4e-5)
        if activation_quantizers else None
    )
    activation_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(activation_optimizer, T_max=iterations, eta_min=0.0)
        if activation_optimizer is not None else None
    )
    dtype_by_name = {name: parameter.dtype for name, parameter in block.named_parameters()}
    basis_deltas, basis_gradients = [], []
    initial_rank_loss = None
    initial_diagonal_loss = None

    for step in range(iterations):
        updated_fisher = False
        if len(basis_deltas) < basis_limit and (
            step == 0 or step % fisher_update_interval == 0
        ):
            delta, gradient = _fisher_basis_sample(
                model, teacher, encoder, image_batches, tokens, block_name, block,
                targets, quantizers, basis_batch_size, temperature, sample_dim,
            )
            basis_deltas.append(delta)
            basis_gradients.append(gradient)
            updated_fisher = True

        indices = torch.randperm(sample_count)[:min(batch_size, sample_count)]
        x = inputs.index_select(sample_dim, indices).to(device)
        if activation_quantizers:
            raw_x = teacher_inputs.index_select(sample_dim, indices).to(device)
            x = torch.where(torch.rand_like(x) < 0.5, x, raw_x)
        target = targets.index_select(sample_dim, indices).to(device)
        overrides = _quantized_parameters(block_name, quantizers, dtype_by_name=dtype_by_name)
        relative_overrides = {
            name[len(block_name) + 1:]: value for name, value in overrides.items()
        }
        prediction = functional_call(block, relative_overrides, (x,))
        rank_loss, diagonal_loss = _official_dplr_fim_components(
            prediction.movedim(sample_dim, 0),
            target.movedim(sample_dim, 0),
            torch.stack(basis_deltas).to(device),
            torch.stack(basis_gradients).to(device),
            damping=damping,
            failure_context={
                "name": block_name, "phase": "FIMA-Q/loss_components", "iteration": step + 1,
                "inputs": x,
                "weight_parameters": [quantizer.alpha for quantizer in quantizers.values()],
                "activation_parameters": [quantizer.scale for quantizer in activation_quantizers],
            },
        )
        if initial_rank_loss is None or updated_fisher:
            initial_rank_loss = rank_loss.detach()
            initial_diagonal_loss = diagonal_loss.detach()
            if initial_rank_loss.item() == 0 or initial_diagonal_loss.item() == 0:
                raise ValueError("FIMA-Q Fisher normalization is zero")
        # rank_weight=0.5 corresponds to the released defaults p1=p2=1.
        loss = 2 * rank_weight * rank_loss / initial_rank_loss
        loss = loss + 2 * (1 - rank_weight) * diagonal_loss / initial_diagonal_loss

        progress = step / max(iterations - 1, 1)
        if progress >= warmup_fraction:
            decay = (progress - warmup_fraction) / (1 - warmup_fraction)
            beta = beta_start + (beta_end - beta_start) * decay
            rounding_loss = rank_loss.new_zeros(())
            for quantizer in quantizers.values():
                rounding = quantizer.rounding()
                rounding_loss = rounding_loss + (
                    1 - (2 * rounding - 1).abs().pow(beta)
                ).sum()
            loss = loss + regularization_weight * rounding_loss

        check_reconstruction_finite(
            [("reconstruction loss", loss)],
            name=block_name, phase="FIMA-Q/reconstruction_loss", iteration=step + 1,
            loss=loss, inputs=x,
            weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
            activation_parameters=[quantizer.scale for quantizer in activation_quantizers],
        )
        optimizer.zero_grad(set_to_none=True)
        if activation_optimizer is not None:
            activation_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        check_activation_quantizer_state(
            named_activations, phase="FIMA-Q/backward", iteration=step + 1,
            check_gradients=True,
            loss=loss, inputs=x,
            weight_parameters=[quantizer.alpha for quantizer in quantizers.values()],
        )
        optimizer.step()
        if activation_optimizer is not None:
            activation_optimizer.step()
            project_activation_scales(
                model, named_activations, phase="FIMA-Q/activation_optimizer_step", iteration=step + 1,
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
                name=f"{block_name}.{name}", phase="FIMA-Q/weight_materialization",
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
    rank,
    fisher_update_interval,
    rank_weight,
    temperature,
    damping,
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
            rank=rank,
            fisher_update_interval=fisher_update_interval,
            rank_weight=rank_weight,
            temperature=temperature,
            damping=damping,
            weight_grids=weight_grids,
        )


def quantize_fima_q(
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
    rank=5,
    fisher_update_interval=None,
    rank_weight=0.5,
    temperature=20.0,
    damping=0.0,
):
    # Optional W/A path uses validation-split calibration and optimization images.
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if activation_bits is not None and (
        isinstance(activation_bits, bool) or not isinstance(activation_bits, int)
        or not 2 <= activation_bits <= 16
    ):
        raise ValueError("activation_bits must be None or an integer from 2 through 16")
    if activation_bits is not None and not (quantize_image and quantize_text):
        raise ValueError("W/A calibration requires both CLIP encoders")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if fisher_update_interval is None:
        if iterations < rank:
            raise ValueError("iterations must be at least rank for the official Fisher schedule")
        fisher_update_interval = iterations // rank
    if (isinstance(fisher_update_interval, bool) or not isinstance(fisher_update_interval, int)
            or fisher_update_interval < 1):
        raise ValueError("fisher_update_interval must be a positive integer")
    numeric = (learning_rate, regularization_weight, beta_start, beta_end,
               warmup_fraction, rank_weight, temperature, damping)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in numeric):
        raise ValueError("Optimization settings must be finite numbers")
    if (learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0
            or not 0 <= warmup_fraction < 1 or not 0 <= rank_weight <= 1
            or temperature <= 0 or damping < 0):
        raise ValueError("Invalid FIMA-Q optimization settings")
    if not quantize_image and not quantize_text:
        return copy.deepcopy(model).eval()

    image_batches = _batches(calibration_images, "calibration_images")
    for images in image_batches:
        if images.ndim != 4 or not images.is_floating_point() or not torch.isfinite(images).all().item():
            raise ValueError("Calibration images must be finite floating-point NCHW tensors")
    if (not isinstance(calibration_tokens, torch.Tensor) or calibration_tokens.ndim != 2
            or calibration_tokens.shape[0] == 0):
        raise ValueError("calibration_tokens must be a non-empty [classes, context_length] tensor")
    if (calibration_tokens.shape[1] != model.context_length
            or calibration_tokens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Invalid CLIP token shape or dtype")
    if (calibration_tokens < 0).any().item() or (calibration_tokens >= model.vocab_size).any().item():
        raise ValueError("Token IDs are outside the CLIP vocabulary")
    optim_batches = _batches(
        calibration_images if optimization_images is None else optimization_images,
        "optimization_images",
    )
    for images in optim_batches:
        if images.ndim != 4 or not images.is_floating_point() or not torch.isfinite(images).all().item():
            raise ValueError("Optimization images must be finite floating-point NCHW tensors")
    sample_count = sum(batch.shape[0] for batch in optim_batches)
    if quantize_image and rank > sample_count:
        raise ValueError("rank cannot exceed the number of validation calibration images")
    if quantize_text and rank > calibration_tokens.shape[0]:
        raise ValueError("rank cannot exceed the number of validation calibration prompts")

    teacher = copy.deepcopy(model).eval()
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
    weight_grids = None
    if activation_bits is not None:
        weight_grids = prepare_clip_quantization(
            result, image_batches, tokens, weight_bits, activation_bits, token_wise=True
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
        rank=rank,
        fisher_update_interval=fisher_update_interval,
        rank_weight=rank_weight,
        temperature=temperature,
        damping=damping,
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
        verify_clip_activation_quantization(result, activation_bits)
        verify_clip_weight_quantization(result, weight_bits)
        summarize_activation_scale_projection(result, "FIMA-Q")
    return result
