import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call

from clip.model import CLIP, ResidualAttentionBlock, VisionTransformer


class _PDQuantizer(nn.Module):
    def __init__(self, weight, output_axis, weight_bits):
        super().__init__()
        if weight.ndim < 2 or not weight.numel() or output_axis not in range(weight.ndim):
            raise ValueError("Expected a non-empty weight tensor and valid output axis")
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        values = weight.detach().to(dtype=dtype)
        if not torch.isfinite(values).all().item():
            raise ValueError("Weights must contain only finite values")
        self.qmax = (1 << (weight_bits - 1)) - 1
        axes = tuple(i for i in range(values.ndim) if i != output_axis)
        maximum = values.abs().amax(dim=axes, keepdim=True)
        safe_maximum = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
        normalized = (values / safe_maximum * self.qmax).clamp(-self.qmax, self.qmax)
        self.register_buffer("maximum", maximum)
        self.register_buffer("floor", normalized.floor())
        fraction = normalized - self.floor
        probability = ((fraction + 0.1) / 1.2).clamp(1e-6, 1 - 1e-6)
        self.alpha = nn.Parameter(torch.logit(probability))

    def rounding(self):
        return (torch.sigmoid(self.alpha) * 1.2 - 0.1).clamp(0, 1)

    def forward(self, hard=False):
        rounding = (self.alpha >= 0).to(self.alpha.dtype) if hard else self.rounding()
        integer = (self.floor + rounding).clamp(-self.qmax, self.qmax)
        return integer / self.qmax * self.maximum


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


def _weight_groups(model, quantize_image, quantize_text):
    groups = []

    def add(encoder, owner_name, entries):
        parameters = dict(model.named_parameters())
        group_entries = []
        for name, output_axis in entries:
            weight = parameters.get(name)
            if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
                raise ValueError("Unsupported CLIP weight: {}".format(name))
            group_entries.append((name, weight, output_axis))
        groups.append((encoder, owner_name, group_entries))

    if quantize_image:
        add("image", None, [("visual.conv1.weight", 0)])
        for name, module in model.named_modules():
            if name.startswith("visual.transformer.") and isinstance(module, ResidualAttentionBlock):
                prefix = name + "."
                add("image", name, [
                    (prefix + "attn.in_proj_weight", 0),
                    (prefix + "attn.out_proj.weight", 0),
                    (prefix + "mlp.c_fc.weight", 0),
                    (prefix + "mlp.c_proj.weight", 0),
                ])
        add("image", None, [("visual.proj", 1)])

    if quantize_text:
        for name, module in model.named_modules():
            if name.startswith("transformer.") and isinstance(module, ResidualAttentionBlock):
                prefix = name + "."
                add("text", name, [
                    (prefix + "attn.in_proj_weight", 0),
                    (prefix + "attn.out_proj.weight", 0),
                    (prefix + "mlp.c_fc.weight", 0),
                    (prefix + "mlp.c_proj.weight", 0),
                ])
        add("text", None, [("text_projection", 1)])

    for _, _, entries in groups:
        if any(weight.ndim != 2 and weight.ndim != 4 for _, weight, _ in entries):
            raise ValueError("Only CLIP linear, attention and patch convolution weights are supported")
    return groups


def _capture_distribution(model, encoder, batches, owner):
    captured = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach())

    handle = owner.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for batch in batches:
                batch = batch.to(next(model.parameters()).device)
                if encoder == "image":
                    model.encode_image(batch)
                else:
                    model.encode_text(batch)
    finally:
        handle.remove()
    if not captured:
        raise ValueError("No validation activations captured for distribution correction")
    activations = torch.cat([x.reshape(-1, x.shape[-1]).float() for x in captured], dim=0)
    mean = activations.mean(dim=0)
    std = activations.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def _distribution_hook(mean, std, strength):
    def hook(_module, inputs):
        x = inputs[0]
        flat = x.reshape(-1, x.shape[-1]).float()
        current_mean = flat.mean(dim=0)
        current_std = flat.std(dim=0, unbiased=False).clamp_min(1e-6)
        target_mean = mean.to(device=x.device)
        target_std = std.to(device=x.device)
        corrected = (flat - current_mean) * (target_std / current_std) + target_mean
        corrected = flat + strength * (corrected - flat)
        return (corrected.reshape_as(x).to(dtype=x.dtype), *inputs[1:])

    return hook


def _prediction_logits(model, images, class_tokens, overrides=None):
    if overrides:
        logits, _ = functional_call(model, overrides, (images, class_tokens))
    else:
        logits, _ = model(images, class_tokens)
    return logits


def quantize_pd_quant(
    model,
    calibration_images=None,
    calibration_tokens=None,
    *,
    weight_bits=8,
    quantize_image=True,
    quantize_text=True,
    iterations=1000,
    learning_rate=0.001,
    regularization_weight=0.01,
    beta_start=20.0,
    beta_end=2.0,
    warmup_fraction=0.2,
    temperature=7.0,
    pd_divisor=0.2,
    reconstruction_weight=1.0,
    distribution_correction=True,
    dc_strength=0.1,
):
    # Optimize rounding against zero-shot logits using validation-only calibration data.
    # CLIP has no BN; DC matches block-input moments to the validation calibration distribution.
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("Encoder selection flags must be booleans")
    if not isinstance(distribution_correction, bool):
        raise ValueError("distribution_correction must be a boolean")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    numeric_options = (learning_rate, regularization_weight, beta_start, beta_end,
                       warmup_fraction, temperature, pd_divisor, reconstruction_weight, dc_strength)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in numeric_options):
        raise ValueError("Optimization settings must be finite numbers")
    if (learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0
            or not 0 <= warmup_fraction < 1 or temperature <= 0 or pd_divisor <= 0
            or reconstruction_weight < 0
            or not 0 <= dc_strength <= 1):
        raise ValueError("Invalid optimization settings")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if not quantize_image and not quantize_text:
        return copy.deepcopy(model).eval()

    image_batches = _batches(calibration_images, "calibration_images")
    tokens = calibration_tokens
    if tokens is None:
        raise ValueError("calibration_tokens must contain zero-shot class prompts")
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] == 0:
        raise ValueError("calibration_tokens must be a non-empty [classes, context_length] tensor")
    if tokens.shape[1] != model.context_length or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Invalid CLIP token shape or dtype")
    if (tokens < 0).any().item() or (tokens >= model.vocab_size).any().item():
        raise ValueError("Token IDs are outside the CLIP vocabulary")
    for batch in image_batches:
        if batch.ndim != 4 or not batch.is_floating_point() or not torch.isfinite(batch).all().item():
            raise ValueError("Image calibration batches must be finite NCHW tensors")
    teacher = copy.deepcopy(model).eval()
    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    tokens = tokens.to(device=device, dtype=torch.long)
    groups = _weight_groups(result, quantize_image, quantize_text)
    teacher_parameters = dict(teacher.named_parameters())
    result_parameters = dict(result.named_parameters())

    for encoder, owner_name, entries in groups:
        distribution = None
        teacher_owner = teacher.get_submodule(owner_name) if owner_name else None
        result_owner = result.get_submodule(owner_name) if owner_name else None
        if distribution_correction and dc_strength > 0 and teacher_owner is not None:
            distribution = _capture_distribution(
                teacher, encoder, image_batches if encoder == "image" else (tokens,), teacher_owner
            )
        correction_handles = []
        if distribution is not None and dc_strength:
            mean, std = distribution
            correction_handles.append(
                teacher_owner.register_forward_pre_hook(_distribution_hook(mean, std, dc_strength))
            )

        teacher_targets = []
        teacher_block_targets = []
        teacher_output_handle = None
        teacher_block_outputs = []
        try:
            if teacher_owner is not None:
                def save_teacher_block_output(_module, _inputs, output):
                    teacher_block_outputs.append(output.detach().cpu())

                teacher_output_handle = teacher_owner.register_forward_hook(save_teacher_block_output)
            with torch.no_grad():
                for batch in image_batches:
                    images = batch.to(device=device)
                    logits = _prediction_logits(teacher, images, tokens)
                    teacher_targets.append(logits.detach().cpu())
                    if teacher_owner is not None:
                        if len(teacher_block_outputs) != len(teacher_targets):
                            raise RuntimeError("Expected one teacher block output per calibration batch")
                        teacher_block_targets.append(teacher_block_outputs[-1])
        finally:
            if teacher_output_handle is not None:
                teacher_output_handle.remove()
            for handle in correction_handles:
                handle.remove()

        quantizers = [
            _PDQuantizer(weight, axis, weight_bits).to(device=device)
            for _, weight, axis in entries
        ]
        optimizer = torch.optim.Adam(
            [quantizer.alpha for quantizer in quantizers],
            lr=learning_rate,
        )
        student_correction = None
        if distribution is not None and dc_strength:
            student_correction = result_owner.register_forward_pre_hook(
                _distribution_hook(*distribution, dc_strength)
            )
        student_block_outputs = []
        student_output_handle = None
        if result_owner is not None:
            def save_student_block_output(_module, _inputs, output):
                student_block_outputs.append(output)

            student_output_handle = result_owner.register_forward_hook(save_student_block_output)

        try:
            for step in range(iterations):
                index = step % len(image_batches)
                images = image_batches[index].to(device=device)
                target = teacher_targets[index].to(device=device)
                student_block_outputs.clear()
                overrides = {}
                for name, parameter in teacher_parameters.items():
                    if ((encoder == "image" and not name.startswith("visual."))
                            or (encoder == "text" and name.startswith("visual."))):
                        overrides[name] = parameter
                quantized_weights = [quantizer() for quantizer in quantizers]
                for (name, _, _), quantized_weight in zip(entries, quantized_weights):
                    overrides[name] = quantized_weight.to(dtype=result_parameters[name].dtype)
                logits = _prediction_logits(result, images, tokens, overrides)
                logits = logits.float()
                target = target.float()
                pd_loss = F.kl_div(
                    F.log_softmax(logits / temperature, dim=1),
                    F.softmax(target / temperature, dim=1),
                    reduction="batchmean",
                ) / pd_divisor
                reconstruction_loss = logits.new_zeros(())
                if result_owner is not None:
                    if len(student_block_outputs) != 1:
                        raise RuntimeError("Expected one student block output per forward pass")
                    block_target = teacher_block_targets[index].to(
                        device=device, dtype=student_block_outputs[0].dtype
                    )
                    reconstruction_loss = F.mse_loss(
                        student_block_outputs[0].float(), block_target.float()
                    )

                progress = step / max(iterations - 1, 1)
                round_loss = logits.new_zeros(())
                if progress >= warmup_fraction:
                    decay = (progress - warmup_fraction) / (1.0 - warmup_fraction)
                    beta = beta_start + (beta_end - beta_start) * decay
                    for quantizer in quantizers:
                        rounding = quantizer.rounding()
                        round_loss = round_loss + (
                            1 - (2 * rounding - 1).abs().pow(beta)
                        ).mean()
                loss = pd_loss + reconstruction_weight * reconstruction_loss
                loss = loss + regularization_weight * round_loss
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite PD-Quant objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        finally:
            if student_output_handle is not None:
                student_output_handle.remove()
            if student_correction is not None:
                student_correction.remove()

        with torch.no_grad():
            for (_, weight, _), quantizer in zip(entries, quantizers):
                value = quantizer(hard=True).to(dtype=weight.dtype)
                if not torch.isfinite(value).all().item():
                    raise ValueError("Quantized weights overflow the original parameter dtype")
                weight.copy_(value)

    return result
