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


# LS-ViT CVPR 2026 adaptation for OpenAI CLIP ViT.
class _LSViTRounder(nn.Module):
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


def _capture_inputs(model, encoder, image_batches, tokens, block):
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
    return torch.cat(captured, dim=1)


def _block_outputs(block, inputs, device, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, inputs.shape[1], batch_size):
            x = inputs[:, start:start + batch_size].to(device)
            outputs.append(block(x).detach().cpu())
    return torch.cat(outputs, dim=1)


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
):
    device = next(model.parameters()).device
    dtypes = {name: parameter.dtype for name, parameter in block.named_parameters()}
    overrides = _weight_overrides(block_name, quantizers, hard=True, dtypes=dtypes)
    deltas, gradients = [], []
    text_delta = None
    text_gradient_sum = None
    image_count = 0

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
            target = targets[:, start:start + count].to(device)
            deltas.append((output - target).movedim(1, 0).reshape(count, -1).cpu())
            gradients.append(gradient.movedim(1, 0).reshape(count, -1).cpu())
        else:
            # Text activations are prompt-specific, so average their KL gradients over validation images.
            target = targets.to(device)
            current_delta = (output - target).movedim(1, 0).reshape(tokens.shape[0], -1)
            current_gradient = gradient.movedim(1, 0).reshape(tokens.shape[0], -1)
            if text_delta is None:
                text_delta = current_delta.cpu()
                text_gradient_sum = torch.zeros_like(text_delta)
            text_gradient_sum.add_(current_gradient.cpu(), alpha=images.shape[0])
            image_count += images.shape[0]

    if encoder == "text":
        if text_delta is None or image_count == 0:
            raise ValueError("No validation samples were used to estimate text-block gradients")
        deltas = [text_delta]
        gradients = [text_gradient_sum / image_count]
    return torch.cat(deltas, dim=0), torch.cat(gradients, dim=0)


def _fit_ls_hessian(deltas, gradients, eps):
    # Use absolute calibration pairs as in the released code to keep the fitted Hessian PSD.
    delta = deltas.abs().float()
    gradient = gradients.abs().float()
    if delta.ndim != 2 or gradient.shape != delta.shape or delta.shape[0] == 0:
        raise ValueError("LS-ViT requires matching non-empty [samples, features] pairs")
    if not torch.isfinite(delta).all().item() or not torch.isfinite(gradient).all().item():
        raise ValueError("LS-ViT calibration pairs must be finite")

    # Eq. 13 fits the diagonal; Eq. 19 fits one shared rank-one factor.
    diagonal = (gradient * delta).mean(dim=0, keepdim=True)
    diagonal = diagonal / (delta.square().mean(dim=0, keepdim=True) + eps)
    inner = (gradient * delta).sum(dim=1, keepdim=True)
    rank_one = (gradient * inner.clamp_min(0).sqrt()).mean(dim=0, keepdim=True)
    rank_one = rank_one / inner.mean().clamp_min(eps)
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
):
    device = next(model.parameters()).device
    inputs = _capture_inputs(model, encoder, image_batches, tokens, block)
    targets = _block_outputs(teacher.get_submodule(block_name), inputs, device, batch_size)
    sample_count = inputs.shape[1]
    quantizers = {
        name: _LSViTRounder(weight, weight_bits).to(device)
        for name, weight in weight_map.items()
    }
    pairs = _collect_pairs(
        model, teacher, encoder, image_batches, tokens, block_name, block,
        targets, quantizers, batch_size, temperature,
    )
    diagonal, rank_one = _fit_ls_hessian(*pairs, eps)
    diagonal, rank_one = diagonal.to(device), rank_one.to(device)

    optimizer = torch.optim.Adam(
        [parameter for quantizer in quantizers.values() for parameter in quantizer.parameters()],
        lr=learning_rate,
    )
    dtypes = {name: parameter.dtype for name, parameter in block.named_parameters()}
    initial_diagonal = None
    initial_rank_one = None

    for step in range(iterations):
        indices = torch.randperm(sample_count)[:min(batch_size, sample_count)]
        x = inputs.index_select(1, indices).to(device)
        target = targets.index_select(1, indices).to(device)
        overrides = _weight_overrides(block_name, quantizers, dtypes=dtypes)
        relative = {
            name[len(block_name) + 1:]: value
            for name, value in overrides.items()
        }
        prediction = functional_call(block, relative, (x,))
        diagonal_loss, rank_one_loss = _ls_reconstruction_loss(
            prediction.movedim(1, 0),
            target.movedim(1, 0),
            diagonal,
            rank_one,
        )
        if initial_diagonal is None:
            floor = torch.finfo(diagonal_loss.dtype).eps
            initial_diagonal = diagonal_loss.detach().clamp_min(floor)
            initial_rank_one = rank_one_loss.detach().clamp_min(floor)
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

        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite LS-ViT reconstruction loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        for name, quantizer in quantizers.items():
            parameter = dict(block.named_parameters())[name]
            value = quantizer(hard=True).to(dtype=parameter.dtype)
            if not torch.isfinite(value).all().item():
                raise ValueError("LS-ViT weights overflow the original parameter dtype")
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
    temperature,
    eps,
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
        )


def quantize_ls_vit(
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
    temperature=20.0,
    eps=1e-8,
):
    # Weight-only CLIP adaptation; QDrop and activation quantization are omitted.
    # Pass validation images and zero-shot class prompt tokens; no dataset is loaded here.
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    integers = (weight_bits, iterations, batch_size)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integers):
        raise ValueError("weight_bits, iterations, and batch_size must be integers")
    if not 2 <= weight_bits <= 16 or iterations < 1 or batch_size < 1:
        raise ValueError("Invalid weight bit-width, iteration count, or batch size")
    numeric = (learning_rate, regularization_weight, beta_start, beta_end,
               warmup_fraction, temperature, eps)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in numeric):
        raise ValueError("Optimization settings must be finite numbers")
    if (learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0
            or not 0 <= warmup_fraction < 1 or temperature <= 0 or eps <= 0):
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

    teacher = copy.deepcopy(model).eval()
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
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
        temperature=temperature,
        eps=eps,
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
