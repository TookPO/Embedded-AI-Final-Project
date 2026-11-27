"""FlexRound weight-only PTQ for OpenAI CLIP ViT (Lee et al., ICML 2023)."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from clip.model import CLIP, VisionTransformer
from .adaround import _batches, _capture, _transformer_targets
from .brecq import _block_io, _block_output


class FlexRoundQuantizer(nn.Module):
    """Learn a positive output grid and element/channel division factors."""

    def __init__(self, weight, output_axis, weight_bits):
        super().__init__()
        if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
            raise ValueError("weight_bits must be an integer from 2 through 16")
        if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
            raise ValueError("Expected a floating-point weight parameter")
        if weight.ndim not in (2, 4) or not weight.numel():
            raise ValueError("Expected a non-empty linear or 2D convolution weight")
        if output_axis not in ((0, 1) if weight.ndim == 2 else (0,)):
            raise ValueError("Invalid output axis for weight shape")
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        values = weight.detach().to(dtype=dtype)
        if not torch.isfinite(values).all().item():
            raise ValueError("Weights must contain only finite values")
        self.register_buffer("weight", values)
        self.qmax = (1 << (weight_bits - 1)) - 1
        axes = tuple(i for i in range(weight.ndim) if i != output_axis)
        maximum = values.abs().amax(dim=axes, keepdim=True)
        # Empty channels have no meaningful grid; their weights remain zero.
        maximum = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
        self.log_grid = nn.Parameter(maximum.log() - math.log(self.qmax))
        self.log_element = nn.Parameter(torch.zeros_like(values))
        self.log_output = nn.Parameter(torch.zeros_like(maximum))
        if weight.ndim == 4:
            self.log_input = nn.Parameter(values.new_zeros((1, values.shape[1], 1, 1)))
        else:
            self.register_parameter("log_input", None)

    def forward(self):
        grid = self.log_grid.exp()
        log_divisor = self.log_grid + self.log_element + self.log_output
        if self.log_input is not None:
            log_divisor = log_divisor + self.log_input
        divisor = log_divisor.exp()
        if not torch.isfinite(grid).all().item() or not torch.isfinite(divisor).all().item() or (divisor == 0).any().item():
            raise ValueError("Non-finite or zero FlexRound scale")
        normalized = self.weight / divisor
        if not torch.isfinite(normalized).all().item():
            raise ValueError("Non-finite normalized FlexRound weights")
        clipped = normalized.clamp(-self.qmax, self.qmax)
        rounded = clipped + (clipped.round() - clipped).detach()
        result = grid * rounded
        if not torch.isfinite(result).all().item():
            raise ValueError("Non-finite FlexRound weights")
        return result


def _optimize(quantizers, inputs, targets, operation, iterations, learning_rate):
    parameters = [p for quantizer in quantizers for p in quantizer.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    dtype = quantizers[0].weight.dtype
    device = quantizers[0].weight.device
    with torch.enable_grad():
        for iteration in range(iterations):
            batch = iteration % len(inputs)
            x = inputs[batch].to(device=device, dtype=dtype)
            target = targets[batch].to(device=device, dtype=dtype)
            loss = F.mse_loss(operation(x, [quantizer() for quantizer in quantizers]), target)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite FlexRound reconstruction loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def _copy_quantized(weight, quantizer):
    rounded = quantizer().to(dtype=weight.dtype)
    if not torch.isfinite(rounded).all().item():
        raise ValueError("FlexRound weights overflow the original parameter dtype")
    weight.copy_(rounded)


def _reconstruct_block(block, inputs, targets, weight_bits, iterations, learning_rate):
    weights = (block.attn.in_proj_weight, block.attn.out_proj.weight,
               block.mlp.c_fc.weight, block.mlp.c_proj.weight)
    quantizers = [FlexRoundQuantizer(weight, 0, weight_bits) for weight in weights]
    _optimize(quantizers, inputs, targets, lambda x, w: _block_output(block, x, w),
              iterations, learning_rate)
    with torch.no_grad():
        for weight, quantizer in zip(weights, quantizers):
            _copy_quantized(weight, quantizer)


def quantize_flexround(model, calibration_images=None, calibration_tokens=None, *,
                       weight_bits=8, quantize_image=True, quantize_text=True,
                       iterations=5000, learning_rate=0.0004):
    """Return a deep-copied OpenAI CLIP ViT with FlexRound fake quantization.

    Pass preprocessed image tensors and/or separate CLIP token tensors, either
    individually or as iterables of batches. No data is selected or loaded;
    iterations must cover every supplied batch at least once. Encoders can be
    selected independently and the returned model is in evaluation mode.

    Residual blocks jointly reconstruct QKV, functional attention output
    projection and both MLP weights against original-model outputs, using the
    partially quantized model's inputs. Patch convolution and image/text
    projection weights are reconstructed individually. Biases, normalization,
    embeddings and activations remain unchanged. Output-column projection
    matrices use their columns as output channels.

    The output grid is learned per output channel, initialized to the RTN
    symmetric max-absolute grid (2-16 bits), unlike the paper's per-tensor
    ImageNet experiments. Positive element and channel division factors are
    optimized in log space with STE rounding and symmetric integer clipping.
    Adam defaults to 5000 iterations and lr 0.0004, as in the paper's 3/4-bit
    ResNet experiments; CLIP and other bit widths may require tuning.

    This CLIP adaptation uses MSE and float32 optimization (float64 for
    float64 weights); original reference outputs retain their model dtype.
    It does not implement activation quantization, integer packing or integer
    acceleration. Calibration activations and a teacher copy require memory.
    Only non-JIT OpenAI CLIP ViT is supported. Input model is not modified.
    """
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError("weight_bits must be an integer from 2 through 16")
    if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
        raise ValueError("encoder selections must be booleans")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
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

    def reconstruct_single(encoder, batches, weight, module, kind, axis):
        inputs = _capture(result, batches, encoder, module, kind, None)
        quantizer = FlexRoundQuantizer(weight, axis, weight_bits)
        if kind == "conv":
            def operation(x, w):
                return F.conv2d(x, w[0], None, module.stride, module.padding, module.dilation, module.groups)
        else:
            def operation(x, w):
                return x @ w[0]
        with torch.no_grad():
            targets = [operation(x.to(device=weight.device, dtype=quantizer.weight.dtype),
                                 [quantizer.weight]).cpu() for x in inputs]
        _optimize([quantizer], inputs, targets, operation, iterations, learning_rate)
        with torch.no_grad():
            _copy_quantized(weight, quantizer)

    def reconstruct_transformer(encoder, batches, target_transformer, teacher_transformer):
        _transformer_targets(target_transformer)
        _transformer_targets(teacher_transformer)
        for block, original in zip(target_transformer.resblocks, teacher_transformer.resblocks):
            inputs, _ = _block_io(result, block, batches, encoder)
            _, targets = _block_io(teacher, original, batches, encoder)
            _reconstruct_block(block, inputs, targets, weight_bits, iterations, learning_rate)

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
