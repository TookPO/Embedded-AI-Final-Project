"""Layer-wise AdaRound weight-only fake quantization for OpenAI CLIP ViT."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from clip.model import CLIP, ResidualAttentionBlock, Transformer, VisionTransformer


class AdaRoundQuantizer(nn.Module):
    """Learn rounding decisions on the symmetric RTN per-output-channel grid."""

    def __init__(self, weight, output_axis, weight_bits):
        super().__init__()
        if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
            raise ValueError("weight_bits must be an integer from 2 through 16")
        if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
            raise ValueError("Expected a floating-point weight parameter")
        if weight.ndim < 2 or not weight.numel() or output_axis not in range(weight.ndim):
            raise ValueError("Expected a non-empty weight tensor and valid output axis")
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        values = weight.detach().to(dtype=dtype)
        if not torch.isfinite(values).all().item():
            raise ValueError("Weights must contain only finite values")
        axes = tuple(i for i in range(values.ndim) if i != output_axis)
        maximum = values.abs().amax(dim=axes, keepdim=True)
        safe_max = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
        self.qmax = (1 << (weight_bits - 1)) - 1
        normalized = (values / safe_max * self.qmax).clamp(-self.qmax, self.qmax)
        self.register_buffer("maximum", maximum)
        self.register_buffer("floor", normalized.floor())
        fraction = normalized - self.floor
        # Stretch sigmoid to [-0.1, 1.1] before clipping, as in AdaRound.
        probability = ((fraction + 0.1) / 1.2).clamp(1e-6, 1 - 1e-6)
        self.alpha = nn.Parameter(torch.log(probability / (1 - probability)))

    def rounding(self):
        return (torch.sigmoid(self.alpha) * 1.2 - 0.1).clamp(0, 1)

    def forward(self, hard=False):
        rounding = (self.alpha >= 0).to(self.alpha.dtype) if hard else self.rounding()
        integer = (self.floor + rounding).clamp(-self.qmax, self.qmax)
        return integer / self.qmax * self.maximum


def reconstruct_layer(weight, inputs, operation, output_axis, weight_bits, *,
                      iterations=1000, learning_rate=0.01,
                      regularization_weight=0.01, beta_start=20.0, beta_end=2.0,
                      warmup_fraction=0.2):
    """Optimize one weight tensor using cached inputs and layer-output MSE.

    Each iteration cycles through one captured calibration batch. Adam optimizes
    the stretched-sigmoid rounding parameters; a rounding regularizer starts
    after the warm-up and beta anneals linearly from 20 to 2 by default.
    Returns the hard-rounded floating-point tensor, not a packed integer tensor.
    """
    if not inputs:
        raise ValueError("At least one calibration input is required")
    quantizer = AdaRoundQuantizer(weight, output_axis, weight_bits)
    original = weight.detach().to(dtype=quantizer.alpha.dtype)
    optimizer = torch.optim.Adam([quantizer.alpha], lr=learning_rate)
    start_regularization = int(iterations * warmup_fraction)
    with torch.enable_grad():
        for iteration in range(iterations):
            x = inputs[iteration % len(inputs)].to(device=weight.device, dtype=original.dtype)
            with torch.no_grad():
                target = operation(x, original)
            prediction = operation(x, quantizer())
            loss = F.mse_loss(prediction, target)
            if iteration >= start_regularization:
                progress = (iteration - start_regularization) / max(1, iterations - start_regularization - 1)
                beta = beta_start + (beta_end - beta_start) * progress
                rounding = quantizer.rounding()
                loss = loss + regularization_weight * (1 - (2 * rounding - 1).abs().pow(beta)).sum()
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite reconstruction loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return quantizer(hard=True).detach().to(dtype=weight.dtype)


def _batches(data, name):
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError("{} is required for the selected encoder".format(name))
    else:
        batches = tuple(data)
    if not batches:
        raise ValueError("{} must contain at least one batch".format(name))
    for batch in batches:
        if not isinstance(batch, torch.Tensor) or batch.ndim == 0 or batch.shape[0] == 0:
            raise ValueError("{} must contain non-empty tensor batches".format(name))
    return batches


def _transformer_targets(transformer):
    if not isinstance(transformer, Transformer) or not getattr(transformer, "resblocks", None):
        raise ValueError("Expected an OpenAI CLIP transformer with residual blocks")
    targets = []
    for block in transformer.resblocks:
        if not isinstance(block, ResidualAttentionBlock) or not isinstance(getattr(block, "attn", None), nn.MultiheadAttention):
            raise ValueError("Unsupported CLIP attention block")
        attn = block.attn
        mlp = getattr(block, "mlp", None)
        if attn.in_proj_weight is None or not isinstance(attn.out_proj, nn.Linear):
            raise ValueError("Expected combined QKV and linear attention output weights")
        if not isinstance(getattr(mlp, "c_fc", None), nn.Linear) or not isinstance(getattr(mlp, "c_proj", None), nn.Linear):
            raise ValueError("Expected CLIP linear MLP layers")
        targets.extend([
            (attn.in_proj_weight, attn, "qkv", 0, block),
            (attn.out_proj.weight, attn, "attention_output", 0, block),
            (mlp.c_fc.weight, mlp.c_fc, "linear", 0, None),
            (mlp.c_proj.weight, mlp.c_proj, "linear", 0, None),
        ])
    return targets


def _attention_input(attn, block, x):
    identity = torch.eye(attn.embed_dim, dtype=x.dtype, device=x.device)
    output, _ = F.multi_head_attention_forward(
        x, x, x, attn.embed_dim, attn.num_heads, attn.in_proj_weight,
        attn.in_proj_bias, attn.bias_k, attn.bias_v, attn.add_zero_attn,
        attn.dropout, identity, None, training=False, need_weights=False,
        attn_mask=block.attn_mask,
    )
    return output


def _capture(model, batches, encoder, module, kind, block):
    captured = []
    current_tokens = [None]

    def store(x):
        if kind == "attention_output":
            x = _attention_input(module, block, x)
        elif kind == "text_projection":
            tokens = current_tokens[0]
            x = x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)]
        captured.append(x.detach().cpu())

    if kind in ("projection", "text_projection"):
        def hook(_module, _args, output):
            store(output.detach())
        handle = module.register_forward_hook(hook)
    else:
        def hook(_module, args):
            store(args[0].detach())
        handle = module.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for batch in batches:
                batch = batch.to(next(model.parameters()).device)
                current_tokens[0] = batch
                if encoder == "image":
                    model.encode_image(batch)
                else:
                    model.encode_text(batch)
    finally:
        handle.remove()
    if len(captured) != len(batches):
        raise ValueError("Expected exactly one layer input per calibration batch")
    return captured


def quantize_adaround(model, calibration_images=None, calibration_tokens=None, *,
                      weight_bits=8, quantize_image=True, quantize_text=True,
                      iterations=1000, learning_rate=0.01, regularization_weight=0.01,
                      beta_start=20.0, beta_end=2.0, warmup_fraction=0.2):
    """Return an independently copied, AdaRounded OpenAI CLIP ViT in eval mode.

    Pass preprocessed image batches as a tensor or iterable of tensors and,
    independently, token batches for text calibration. Batches are cycled in
    order; iterations must be at least the number of batches for each encoder.
    No data is sampled or loaded here. Images must match CLIP preprocessing.
    Enable each encoder separately. The source model is never modified.

    The 2-16 bit symmetric per-output-channel grid matches RTN. Patch convolution,
    QKV, attention output, MLP and final image/text projections are included;
    bias, normalization, embeddings and activations are unchanged. Each layer
    reconstructs its original-weight output on the current model's inputs.
    Defaults use Adam, 1000 iterations, learning rate 0.01, rounding regularizer
    0.01, beta 20->2 and 20% warm-up. Tune these for the calibration workload.
    This is fake quantization: no low-bit packing or integer acceleration.
    ResNet, JIT and non-OpenAI CLIP are unsupported.
    """
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("encoder selections must be booleans")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    for name, value in (("learning_rate", learning_rate), ("regularization_weight", regularization_weight),
                        ("beta_start", beta_start), ("beta_end", beta_end), ("warmup_fraction", warmup_fraction)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("{} must be finite".format(name))
    if learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0 or not 0 <= warmup_fraction < 1:
        raise ValueError("Invalid optimization settings")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    image_batches = _batches(calibration_images, "calibration_images") if quantize_image else ()
    text_batches = _batches(calibration_tokens, "calibration_tokens") if quantize_text else ()
    if iterations < max(len(image_batches), len(text_batches)):
        raise ValueError("iterations must be at least the number of calibration batches per encoder")
    for batch in image_batches:
        if batch.ndim != 4 or not batch.is_floating_point() or not torch.isfinite(batch).all().item():
            raise ValueError("Image calibration batches must be finite floating-point NCHW tensors")
    for batch in text_batches:
        if batch.ndim != 2 or batch.shape[1] != model.context_length or batch.dtype not in (torch.int32, torch.int64):
            raise ValueError("Token calibration batches must be integer tensors with CLIP context length")
        if (batch < 0).any().item() or (batch >= model.vocab_size).any().item():
            raise ValueError("Calibration token IDs are outside the vocabulary")

    result = copy.deepcopy(model).eval()
    settings = dict(iterations=iterations, learning_rate=learning_rate,
                    regularization_weight=regularization_weight, beta_start=beta_start,
                    beta_end=beta_end, warmup_fraction=warmup_fraction)
    targets = []
    if quantize_image:
        if not isinstance(result.visual.conv1, nn.Conv2d):
            raise ValueError("Expected a CLIP ViT patch convolution")
        targets.append(("image", result.visual.conv1.weight, result.visual.conv1, "conv", 0, None))
        targets.extend(("image", *target) for target in _transformer_targets(result.visual.transformer))
        targets.append(("image", result.visual.proj, result.visual.ln_post, "projection", 1, None))
    if quantize_text:
        targets.extend(("text", *target) for target in _transformer_targets(result.transformer))
        targets.append(("text", result.text_projection, result.ln_final, "text_projection", 1, None))
    for encoder, weight, module, kind, axis, block in targets:
        batches = image_batches if encoder == "image" else text_batches
        inputs = _capture(result, batches, encoder, module, kind, block)
        if kind == "conv":
            def operation(x, w):
                return F.conv2d(x, w, None, module.stride, module.padding, module.dilation, module.groups)
        elif kind in ("projection", "text_projection"):
            def operation(x, w):
                return x @ w
        else:
            def operation(x, w):
                return F.linear(x, w)
        quantized = reconstruct_layer(weight, inputs, operation, axis, weight_bits, **settings)
        with torch.no_grad():
            weight.copy_(quantized)
    return result
