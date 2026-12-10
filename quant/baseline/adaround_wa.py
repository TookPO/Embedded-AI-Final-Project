"""Layer-wise AdaRound with calibrated activation quantization (W/A) for the CLIP ViT image encoder."""

import copy
import math

import torch
import torch.nn.functional as F

from clip.model import CLIP, VisionTransformer
from quant.activation_quant import (
    AffineActivationQuantizer,
    LearnedWeightQuantizer,
    WeightQuantizationGrid,
    check_reconstruction_finite,
    prepare_clip_quantization,
    summarize_activation_scale_projection,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)


def _batches(data, name):
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError(f"{name} is required")
    else:
        batches = tuple(data)
    if not batches:
        raise ValueError(f"{name} must contain at least one batch")
    for batch in batches:
        if (not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] == 0
                or not batch.is_floating_point() or not torch.isfinite(batch).all().item()):
            raise ValueError(f"{name} must contain finite floating-point NCHW batches")
    return batches


def _capture(model, quantizer, image_batches, batch_size):
    """Outputs of ``quantizer`` (= the next layer's input) over the image batches."""
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output.detach())

    device = next(model.parameters()).device
    handle = quantizer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for images in image_batches:
                for start in range(0, images.shape[0], batch_size):
                    model.encode_image(images[start:start + batch_size].to(device))
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("No layer inputs were captured")
    return torch.cat(captured, dim=0)


def _image_sites(model):
    """(quantizer path, activation quantizers enabled before capture, weight owner, weight name, kind, grid key)."""
    sites = [("visual.conv1.input_quantizer", ("visual.conv1.input_quantizer",),
              "visual.conv1", "weight", "conv", "visual.conv1.weight")]
    for index in range(len(model.visual.transformer.resblocks)):
        block = f"visual.transformer.resblocks.{index}"
        sites.extend((
            (f"{block}.attn.qkv_input_quantizer", (f"{block}.attn.qkv_input_quantizer",),
             f"{block}.attn", "in_proj_weight", "linear", f"{block}.attn.in_proj_weight"),
            (f"{block}.attn.projection_input_quantizer",
             tuple(f"{block}.attn.{name}" for name in (
                 "query_quantizer", "key_quantizer", "probability_quantizer",
                 "value_quantizer", "projection_input_quantizer",
             )),
             f"{block}.attn.out_proj", "weight", "linear", f"{block}.attn.out_proj.weight"),
            (f"{block}.mlp.c_fc.input_quantizer", (f"{block}.mlp.c_fc.input_quantizer",),
             f"{block}.mlp.c_fc", "weight", "linear", f"{block}.mlp.c_fc.weight"),
            (f"{block}.mlp.c_proj.input_quantizer", (f"{block}.mlp.c_proj.input_quantizer",),
             f"{block}.mlp.c_proj", "weight", "linear", f"{block}.mlp.c_proj.weight"),
        ))
    sites.append(("visual.projection_input_quantizer", ("visual.projection_input_quantizer",),
                  "visual", "proj", "projection", "visual.proj"))
    return sites


def _bias(owner, kind, name):
    if kind == "projection":
        return None
    if name == "in_proj_weight":
        return owner.in_proj_bias
    return owner.bias


def _operation(owner, kind):
    if kind == "conv":
        def run(x, weight, bias):
            return F.conv2d(x, weight, bias, owner.stride, owner.padding, owner.dilation, owner.groups)
    elif kind == "projection":
        def run(x, weight, _bias):
            return x @ weight
    else:
        def run(x, weight, bias):
            return F.linear(x, weight, bias)
    return run


def _reconstruct_layer(name, weight, bias, grid, operation, quantized_inputs, raw_inputs, *,
                       weight_bits, transpose, iterations, batch_size, learning_rate,
                       regularization_weight, beta_start, beta_end, warmup_fraction):
    """AdaRound: min ||W x_fp - W_hat x_q||^2 + lambda * f_reg(V) on a fixed calibrated grid."""
    device = weight.device
    fp_weight = weight.detach().float()
    rounder = LearnedWeightQuantizer(fp_weight.t() if transpose else fp_weight, weight_bits, grid).to(device)
    optimizer = torch.optim.Adam(rounder.parameters(), lr=learning_rate)
    bias = None if bias is None else bias.detach().float()
    count = quantized_inputs.shape[0]
    loss = None
    x = None
    for step in range(iterations):
        indices = torch.randperm(count, device=quantized_inputs.device)[:min(batch_size, count)]
        x = quantized_inputs.index_select(0, indices).to(device).float()
        with torch.no_grad():
            target = operation(raw_inputs.index_select(0, indices).to(device).float(), fp_weight, bias)
        soft = rounder()
        prediction = operation(x, soft.t() if transpose else soft, bias)
        loss = F.mse_loss(prediction, target)
        progress = step / max(iterations - 1, 1)
        if progress >= warmup_fraction:
            decay = (progress - warmup_fraction) / (1 - warmup_fraction)
            beta = beta_start + (beta_end - beta_start) * decay
            rounding = rounder.rounding()
            loss = loss + regularization_weight * (1 - (2 * rounding - 1).abs().pow(beta)).sum()
        check_reconstruction_finite(
            [("reconstruction loss", loss)], name=name, phase="AdaRound/loss",
            iteration=step + 1, loss=loss, inputs=x, weight_parameters=[rounder.alpha],
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        value = rounder(hard=True)
        check_reconstruction_finite(
            [("quantized weight", value)], name=name, phase="AdaRound/weight_materialization",
            iteration=iterations, loss=loss, inputs=x, weight_parameters=[rounder.alpha],
            gradients_available=True,
        )
        value = (value.t() if transpose else value).to(dtype=weight.dtype)
        weight.copy_(value)
    scale = rounder.scale.t() if transpose else rounder.scale
    zero_point = rounder.zero_point.t() if transpose else rounder.zero_point
    if not transpose:
        shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
    return WeightQuantizationGrid(weight_bits, scale, zero_point)


def quantize_adaround_wa(
    model,
    calibration_images,
    calibration_tokens,
    *,
    weight_bits=3,
    activation_bits=3,
    optimization_images=None,
    quantize_image=True,
    quantize_text=False,
    iterations=20000,
    batch_size=32,
    learning_rate=1e-3,
    regularization_weight=0.01,
    beta_start=20.0,
    beta_end=2.0,
    warmup_fraction=0.2,
    capture_batch_size=64,
    keep_inputs_on_device=True,
):
    """Return a copied CLIP ViT whose image encoder is AdaRound W/A fake-quantized.

    Follows Nagel et al., ``Up or Down? Adaptive Rounding for Post-Training
    Quantization`` (ICML 2020): each weight layer learns its rounding on a fixed
    grid by minimizing the layer-output MSE ||W x - W_hat x_q||^2 plus the
    annealed rounding regularizer (Adam, beta 20 -> 2, 20% warm-up), one layer
    at a time in forward order. ``x`` is the full-precision layer input and
    ``x_q`` the input of the partially quantized model (earlier layers rounded,
    their activation quantizers on), i.e. the asymmetric AdaRound objective.

    Grids and activation quantizers come from the repository's shared W/A
    calibration (``prepare_clip_quantization``, token-wise; patch input A8), the
    same starting point LS-ViT uses, so only the rounding method differs.
    Activation scales stay at their calibrated values (AdaRound does not learn
    them). The result has the same quantizer/grid layout as the LS-ViT stages and
    passes ``verify_clip_{weight,activation}_quantization``. The text encoder is
    not supported and stays FP32 (``quantize_text`` must be False).
    """
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP ViT models are supported")
    if quantize_image is not True or quantize_text is not False:
        raise ValueError("AdaRound W/A supports the image encoder only (quantize_image=True, quantize_text=False)")
    for name, value, low in (("weight_bits", weight_bits, 2), ("activation_bits", activation_bits, 2),
                             ("iterations", iterations, 1), ("batch_size", batch_size, 1),
                             ("capture_batch_size", capture_batch_size, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"{name} must be an integer >= {low}")
    if weight_bits > 16 or activation_bits > 16:
        raise ValueError("Bit widths must be at most 16")
    numeric = (learning_rate, regularization_weight, beta_start, beta_end, warmup_fraction)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in numeric):
        raise ValueError("Optimization settings must be finite numbers")
    if (learning_rate <= 0 or regularization_weight < 0 or beta_start <= 0 or beta_end <= 0
            or not 0 <= warmup_fraction < 1):
        raise ValueError("Invalid AdaRound optimization settings")
    image_batches = _batches(calibration_images, "calibration_images")
    optim_batches = _batches(
        calibration_images if optimization_images is None else optimization_images, "optimization_images"
    )
    if (not isinstance(calibration_tokens, torch.Tensor) or calibration_tokens.ndim != 2
            or calibration_tokens.shape[1] != model.context_length):
        raise ValueError("calibration_tokens must be a [classes, context_length] tensor")

    result = copy.deepcopy(model).eval()
    device = next(result.parameters()).device
    tokens = calibration_tokens.to(device=device, dtype=torch.long)
    grids = prepare_clip_quantization(
        result, image_batches, tokens, weight_bits, activation_bits, token_wise=True,
        quantize_image=True, quantize_text=False,
    )
    # prepare_clip_quantization leaves every activation quantizer disabled, so this copy
    # is the full-precision (LayerNorm-reparameterized, function-preserving) reference.
    teacher = copy.deepcopy(result).eval()
    scale_flags = []
    for module in result.modules():
        if isinstance(module, AffineActivationQuantizer):
            module.qdrop_enabled = False
            scale_flags.append((module.scale, module.scale.requires_grad))
            module.scale.requires_grad_(False)

    frozen = [(parameter, parameter.requires_grad) for parameter in result.parameters()]
    for parameter, _ in frozen:
        parameter.requires_grad_(False)
    storage = device if keep_inputs_on_device else torch.device("cpu")
    try:
        for quantizer_path, enable, owner_path, weight_name, kind, grid_key in _image_sites(result):
            for path in enable:
                quantizer = result.get_submodule(path)
                if not isinstance(quantizer, AffineActivationQuantizer):
                    raise ValueError(f"{path} has not been calibrated")
                quantizer.enabled = True
            quantized_inputs = _capture(
                result, result.get_submodule(quantizer_path), optim_batches, capture_batch_size
            ).to(storage)
            raw_inputs = _capture(
                teacher, teacher.get_submodule(quantizer_path), optim_batches, capture_batch_size
            ).to(storage)
            owner = result.get_submodule(owner_path)
            weight = getattr(owner, weight_name)
            transpose = kind == "projection"
            grid = grids[grid_key]
            grid_module = _reconstruct_layer(
                f"{owner_path}.{weight_name}", weight, _bias(owner, kind, weight_name), grid,
                _operation(owner, kind), quantized_inputs, raw_inputs,
                weight_bits=weight_bits, transpose=transpose, iterations=iterations,
                batch_size=batch_size, learning_rate=learning_rate,
                regularization_weight=regularization_weight, beta_start=beta_start,
                beta_end=beta_end, warmup_fraction=warmup_fraction,
            )
            setattr(owner, weight_name + "_quantization_grid", grid_module)
            del quantized_inputs, raw_inputs
            print(f"AdaRound W{weight_bits}A{activation_bits}: {owner_path}.{weight_name} done", flush=True)
    finally:
        for parameter, requires_grad in frozen:
            parameter.requires_grad_(requires_grad)
    for scale, requires_grad in scale_flags:
        scale.requires_grad_(requires_grad)
    scope = {"quantize_image": True, "quantize_text": False}
    verify_clip_activation_quantization(result, activation_bits, **scope)
    verify_clip_weight_quantization(result, weight_bits, **scope)
    summarize_activation_scale_projection(result, "AdaRound")
    return result
