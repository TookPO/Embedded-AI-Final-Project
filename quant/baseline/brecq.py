"""BRECQ-style block reconstruction for OpenAI CLIP ViT weight-only PTQ."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from clip.model import CLIP, VisionTransformer
from .adaround import AdaRoundQuantizer, _batches, _capture, _transformer_targets, reconstruct_layer


def _block_output(block, x, weights):
    """Run a CLIP residual block with differentiable replacement weights."""
    attention = block.attn
    dtype = x.dtype

    def value(tensor):
        return None if tensor is None else tensor.detach().to(dtype=dtype)

    def layer_norm(tensor, layer):
        return F.layer_norm(tensor, layer.normalized_shape,
                            value(layer.weight), value(layer.bias), layer.eps)

    normalized = layer_norm(x, block.ln_1)
    mask = value(block.attn_mask)
    attention_output, _ = F.multi_head_attention_forward(
        normalized, normalized, normalized, attention.embed_dim, attention.num_heads,
        weights[0], value(attention.in_proj_bias), value(attention.bias_k),
        value(attention.bias_v), attention.add_zero_attn, attention.dropout,
        weights[1], value(attention.out_proj.bias), training=False,
        need_weights=False, attn_mask=mask,
    )
    x = x + attention_output
    hidden = F.linear(layer_norm(x, block.ln_2), weights[2], value(block.mlp.c_fc.bias))
    hidden = block.mlp.gelu(hidden)
    return x + F.linear(hidden, weights[3], value(block.mlp.c_proj.bias))


def _block_io(model, block, batches, encoder):
    inputs, outputs = [], []

    def hook(_module, args, output):
        inputs.append(args[0].detach().cpu())
        outputs.append(output.detach().cpu())

    handle = block.register_forward_hook(hook)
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
    if len(inputs) != len(batches):
        raise ValueError("Expected one block invocation per calibration batch")
    return inputs, outputs


def _reconstruct_block(block, inputs, targets, weight_bits, settings):
    weights = (block.attn.in_proj_weight, block.attn.out_proj.weight,
               block.mlp.c_fc.weight, block.mlp.c_proj.weight)
    quantizers = [AdaRoundQuantizer(weight, 0, weight_bits) for weight in weights]
    optimizer = torch.optim.Adam([q.alpha for q in quantizers], lr=settings["learning_rate"])
    iterations = settings["iterations"]
    warmup = int(iterations * settings["warmup_fraction"])
    with torch.enable_grad():
        for iteration in range(iterations):
            batch = iteration % len(inputs)
            dtype = quantizers[0].alpha.dtype
            x = inputs[batch].to(device=weights[0].device, dtype=dtype)
            target = targets[batch].to(device=weights[0].device, dtype=dtype)
            output = _block_output(block, x, [q() for q in quantizers])
            loss = F.mse_loss(output, target)
            if iteration >= warmup:
                progress = (iteration - warmup) / max(1, iterations - warmup - 1)
                beta = settings["beta_start"] + (settings["beta_end"] - settings["beta_start"]) * progress
                regularizer = sum((1 - (2 * q.rounding() - 1).abs().pow(beta)).sum()
                                  for q in quantizers)
                loss = loss + settings["regularization_weight"] * regularizer
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite block reconstruction loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        for weight, quantizer in zip(weights, quantizers):
            weight.copy_(quantizer(hard=True).to(dtype=weight.dtype))


def quantize_brecq(model, calibration_images=None, calibration_tokens=None, *,
                   weight_bits=8, quantize_image=True, quantize_text=True,
                   iterations=1000, learning_rate=0.01, regularization_weight=0.01,
                   beta_start=20.0, beta_end=2.0, warmup_fraction=0.2):
    """Return a deep-copied OpenAI CLIP ViT with BRECQ-style fake quantization.

    Images are preprocessed NCHW tensors; text uses separate CLIP token tensors.
    Pass one tensor or an iterable of batches per selected encoder. No samples
    are chosen here; iterations must cover every supplied batch at least once.
    Both selected encoders are reconstructed independently, in model order.

    Each transformer residual block jointly optimizes QKV, attention output and
    both MLP weights against its original-model output, using the partially
    quantized model's input (asymmetric reconstruction). Inputs and targets
    are cached on CPU per block. Patch convolution and final projections are
    reconstructed as individual layers. Bias, norms, embeddings and activation
    tensors are not quantized. The per-channel symmetric grid matches RTN and
    AdaRound (2-16 bits); projection columns are output channels.

    Uses MSE block reconstruction and AdaRound soft-round regularization with
    Adam; defaults are 1000 iterations, lr 0.01, regularization 0.01, beta
    20->2 and 20% warm-up. Unlike the full BRECQ work, this CLIP adaptation
    does not implement Fisher weighting, activation or mixed-precision
    quantization. Optimization uses float32 (float64 for float64 weights),
    including for models loaded with fp16 weights; reference outputs use the
    original model's dtype. Returned weights retain their original dtype.
    This does not pack low-bit weights or accelerate inference. Requires
    calibration storage, a full-precision teacher copy and an eval-mode ViT;
    ResNet, JIT and non-OpenAI CLIP are unsupported. No datasets are loaded.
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

    teacher = copy.deepcopy(model).eval()
    result = copy.deepcopy(model).eval()
    settings = dict(iterations=iterations, learning_rate=learning_rate,
                    regularization_weight=regularization_weight, beta_start=beta_start,
                    beta_end=beta_end, warmup_fraction=warmup_fraction)

    def reconstruct_single(encoder, batches, weight, module, kind, axis):
        inputs = _capture(result, batches, encoder, module, kind, None)
        if kind == "conv":
            def operation(x, w):
                return F.conv2d(x, w, None, module.stride, module.padding, module.dilation, module.groups)
        else:
            def operation(x, w):
                return x @ w
        rounded = reconstruct_layer(weight, inputs, operation, axis, weight_bits, **settings)
        with torch.no_grad():
            weight.copy_(rounded)

    def reconstruct_transformer(encoder, batches, target_transformer, teacher_transformer):
        _transformer_targets(target_transformer)
        _transformer_targets(teacher_transformer)
        for block, original in zip(target_transformer.resblocks, teacher_transformer.resblocks):
            inputs, _ = _block_io(result, block, batches, encoder)
            _, targets = _block_io(teacher, original, batches, encoder)
            _reconstruct_block(block, inputs, targets, weight_bits, settings)

    if quantize_image:
        if not isinstance(result.visual.conv1, nn.Conv2d):
            raise ValueError("Expected a CLIP ViT patch convolution")
        reconstruct_single("image", image_batches, result.visual.conv1.weight, result.visual.conv1, "conv", 0)
        reconstruct_transformer("image", image_batches, result.visual.transformer, teacher.visual.transformer)
        reconstruct_single("image", image_batches, result.visual.proj, result.visual.ln_post, "projection", 1)
    if quantize_text:
        reconstruct_transformer("text", text_batches, result.transformer, teacher.transformer)
        reconstruct_single("text", text_batches, result.text_projection, result.ln_final, "text_projection", 1)
    return result
