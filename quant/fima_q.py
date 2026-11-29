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


class _FIMAQuantizer(nn.Module):
    def __init__(self, weight, weight_bits):
        super().__init__()
        if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
            raise ValueError("Expected a non-empty floating-point linear weight")
        if not torch.isfinite(weight).all().item():
            raise ValueError("Weights must contain only finite values")
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        values = weight.detach().to(dtype=dtype)
        self.qmax = (1 << (weight_bits - 1)) - 1
        maxima = values.abs().amax(dim=1, keepdim=True)
        maxima = torch.where(maxima == 0, torch.ones_like(maxima), maxima)
        normalized = (values / maxima * self.qmax).clamp(-self.qmax, self.qmax)
        self.register_buffer("maxima", maxima)
        self.register_buffer("floor", normalized.floor())
        fraction = normalized - self.floor
        probability = ((fraction + 0.1) / 1.2).clamp(1e-6, 1 - 1e-6)
        self.alpha = nn.Parameter(torch.logit(probability))

    def rounding(self):
        return (torch.sigmoid(self.alpha) * 1.2 - 0.1).clamp(0, 1)

    def forward(self, hard=False):
        rounding = (self.alpha >= 0).to(self.alpha.dtype) if hard else self.rounding()
        integer = (self.floor + rounding).clamp(-self.qmax, self.qmax)
        return integer / self.qmax * self.maxima


def _dplr_fim_components(
    prediction,
    target,
    reference_deltas,
    reference_gradients,
    *,
    damping=1e-6,
    eps=1e-8,
):
    # Use paper Eqs. 14 and 18-21; official code instead uses A B Aᵀ and |g|-weighted diagonal loss.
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


def _capture_block_inputs(model, encoder, image_batches, tokens, block):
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
    return torch.cat(captured, dim=1)


def _block_targets(block, inputs, device, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, inputs.shape[1], batch_size):
            x = inputs[:, start:start + batch_size].to(device)
            outputs.append(block(x).detach().cpu())
    return torch.cat(outputs, dim=1)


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
    inputs,
    targets,
    quantizers,
    basis_index,
    basis_batch_size,
    temperature,
):
    device = next(model.parameters()).device
    sample_count = inputs.shape[1] if inputs is not None else targets.shape[1]
    start = basis_index * basis_batch_size % sample_count
    count = min(basis_batch_size, sample_count - start)
    if encoder == "image":
        image = _select_image_batch(image_batches, start, count).to(device)
        target_block_output = targets[:, start:start + count].to(device)
        class_slice = slice(None)
    else:
        image_count = sum(x.shape[0] for x in image_batches)
        image_start = basis_index * basis_batch_size % image_count
        image_size = min(basis_batch_size, image_count - image_start)
        image = _select_image_batch(image_batches, image_start, image_size).to(device)
        target_block_output = targets[:, start:start + count].to(device)
        class_slice = slice(start, start + count)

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
            hard=True,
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
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    if encoder == "text":
        output = output[:, class_slice]
        gradient = gradient[:, class_slice]
    delta = (output - target_block_output).movedim(1, 0).reshape(count, -1)
    gradient = gradient.movedim(1, 0).reshape(count, -1)
    # Paper equations use signed bases; the released code averages absolute values.
    return delta.mean(dim=0).cpu(), gradient.mean(dim=0).cpu()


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
):
    device = next(model.parameters()).device
    inputs = _capture_block_inputs(model, encoder, image_batches, tokens, block)
    targets = _block_targets(teacher.get_submodule(block_name), inputs, device, batch_size)
    sample_count = inputs.shape[1]
    basis_batch_size = max(1, min(batch_size, sample_count // rank))
    basis_limit = min(rank, math.ceil(sample_count / basis_batch_size))
    if basis_limit < 1:
        raise ValueError("At least one validation calibration sample is required")
    quantizers = {
        name: _FIMAQuantizer(weight, weight_bits).to(device)
        for name, weight in weight_map.items()
    }
    optimizer = torch.optim.Adam(
        [parameter for quantizer in quantizers.values() for parameter in quantizer.parameters()],
        lr=learning_rate,
    )
    dtype_by_name = {name: parameter.dtype for name, parameter in block.named_parameters()}
    basis_deltas, basis_gradients = [], []
    initial_rank_loss = None
    initial_diagonal_loss = None

    for step in range(iterations):
        if len(basis_deltas) < basis_limit and (
            step == 0 or step % fisher_update_interval == 0
        ):
            delta, gradient = _fisher_basis_sample(
                model, teacher, encoder, image_batches, tokens, block_name, block,
                inputs, targets, quantizers, len(basis_deltas), basis_batch_size, temperature,
            )
            basis_deltas.append(delta)
            basis_gradients.append(gradient)

        indices = torch.randperm(sample_count)[:min(batch_size, sample_count)]
        x = inputs.index_select(1, indices).to(device)
        target = targets.index_select(1, indices).to(device)
        overrides = _quantized_parameters(block_name, quantizers, dtype_by_name=dtype_by_name)
        relative_overrides = {
            name[len(block_name) + 1:]: value for name, value in overrides.items()
        }
        prediction = functional_call(block, relative_overrides, (x,))
        rank_loss, diagonal_loss = _dplr_fim_components(
            prediction.movedim(1, 0),
            target.movedim(1, 0),
            torch.stack(basis_deltas).to(device),
            torch.stack(basis_gradients).to(device),
            damping=damping,
        )
        if initial_rank_loss is None:
            floor = torch.finfo(rank_loss.dtype).eps
            initial_rank_loss = rank_loss.detach().clamp_min(floor)
            initial_diagonal_loss = diagonal_loss.detach().clamp_min(floor)
        # Normalize both terms by their first-step values, as in the released reconstruction code.
        loss = rank_weight * rank_loss / initial_rank_loss
        loss = loss + (1 - rank_weight) * diagonal_loss / initial_diagonal_loss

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

        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite FIMA-Q reconstruction loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        for name, quantizer in quantizers.items():
            parameter = dict(block.named_parameters())[name]
            value = quantizer(hard=True).to(dtype=parameter.dtype)
            if not torch.isfinite(value).all().item():
                raise ValueError("FIMA-Q weights overflow the original parameter dtype")
            parameter.copy_(value)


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
        )


def quantize_fima_q(
    model,
    calibration_images,
    calibration_tokens,
    *,
    weight_bits=4,
    quantize_image=True,
    quantize_text=True,
    iterations=20000,
    batch_size=32,
    learning_rate=4e-5,
    regularization_weight=0.01,
    beta_start=20.0,
    beta_end=2.0,
    warmup_fraction=0.2,
    rank=5,
    fisher_update_interval=200,
    rank_weight=0.5,
    temperature=20.0,
    damping=1e-6,
):
    # Weight-only CLIP adaptation; patch/projection weights and activations remain full precision.
    # Pass validation-split images and zero-shot class prompts; no dataset is loaded here.
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")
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
            or temperature <= 0 or damping <= 0):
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
    sample_count = sum(batch.shape[0] for batch in image_batches)
    if quantize_image and rank > sample_count:
        raise ValueError("rank cannot exceed the number of validation calibration images")
    if quantize_text and rank > calibration_tokens.shape[0]:
        raise ValueError("rank cannot exceed the number of validation calibration prompts")

    teacher = copy.deepcopy(model).eval()
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    image_batches = tuple(batch.to(device=device) for batch in image_batches)
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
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
    )

    image_parameters = None
    if quantize_image:
        _quantize_encoder(result, teacher, "image", image_batches, tokens, **options)
        image_parameters = {
            name: parameter.detach().cpu().clone()
            for name, parameter in result.named_parameters()
            if name.startswith("visual.")
        }
    if quantize_text:
        if image_parameters is not None:
            teacher_parameters = dict(teacher.named_parameters())
            with torch.no_grad():
                for name, parameter in result.named_parameters():
                    if name.startswith("visual."):
                        parameter.copy_(teacher_parameters[name])
        _quantize_encoder(result, teacher, "text", image_batches, tokens, **options)
        if image_parameters is not None:
            with torch.no_grad():
                for name, parameter in result.named_parameters():
                    if name in image_parameters:
                        parameter.copy_(image_parameters[name].to(device=parameter.device))
    return result
