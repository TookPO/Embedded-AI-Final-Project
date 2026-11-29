import copy
import math

import torch
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .baseline.l1 import _narrow_linear_input, _narrow_linear_output
from .baseline.taylor import _class_tokens


def _batches(data, name):
    if isinstance(data, torch.Tensor):
        batches = (data,)
    elif data is None:
        raise ValueError(f"{name} are required")
    else:
        batches = tuple(data)
    if not batches:
        raise ValueError(f"{name} must contain at least one batch")
    return batches


def _image_batches(images):
    batches = _batches(images, "calibration_images")
    for index, batch in enumerate(batches):
        if (not isinstance(batch, torch.Tensor) or batch.ndim != 4
                or batch.shape[0] == 0 or not batch.is_floating_point()
                or not torch.isfinite(batch).all().item()):
            raise ValueError(
                f"Calibration image batch {index} must be a non-empty finite NCHW tensor"
            )
    return batches


def _mlp_layers(transformer, encoder):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder} encoder must contain CLIP Transformer residual blocks")
    layers = []
    for index, block in enumerate(transformer.resblocks):
        mlp = getattr(block, "mlp", None)
        c_fc = getattr(mlp, "c_fc", None)
        activation = getattr(mlp, "gelu", None)
        c_proj = getattr(mlp, "c_proj", None)
        if (not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear)
                or not isinstance(activation, nn.Module)):
            raise ValueError(
                f"Unsupported {encoder} residual block {index}: expected c_fc, gelu, and c_proj"
            )
        if c_fc.out_features != c_proj.in_features:
            raise ValueError(f"Invalid {encoder} MLP dimensions in residual block {index}")
        layers.append((block, activation, c_fc, c_proj))
    return layers


def _run_batches(model, encoder, batches, batch_size):
    device = next(model.parameters()).device
    with torch.no_grad():
        if encoder == "image":
            for batch in batches:
                for start in range(0, batch.shape[0], batch_size):
                    model.encode_image(batch[start:start + batch_size].to(device))
        else:
            for batch in batches:
                for start in range(0, batch.shape[0], batch_size):
                    model.encode_text(batch[start:start + batch_size].to(device))


def _activation_energy(model, layers, batches, encoder, batch_size):
    sums = [torch.zeros(c_fc.out_features, dtype=torch.float64) for _, _, c_fc, _ in layers]
    counts = [0 for _ in layers]
    handles = []

    def make_hook(index):
        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor) or output.shape[-1] != sums[index].numel():
                raise RuntimeError(f"Unexpected {encoder} MLP activation in block {index}")
            flattened = output.detach().reshape(-1, output.shape[-1]).float()
            sums[index].add_(flattened.square().sum(dim=0).double().cpu())
            counts[index] += flattened.shape[0]
        return capture

    for index, (_, activation, _, _) in enumerate(layers):
        handles.append(activation.register_forward_hook(make_hook(index)))
    try:
        _run_batches(model, encoder, batches, batch_size)
    finally:
        for handle in handles:
            handle.remove()
    scores = []
    for index, (total, count, (_, _, _, c_proj)) in enumerate(zip(sums, counts, layers)):
        if count == 0:
            raise ValueError(f"No {encoder} MLP activations were measured in block {index}")
        energy = total / count
        weight_norm = torch.linalg.vector_norm(c_proj.weight.detach().float(), dim=0).cpu().double()
        scores.append(energy * weight_norm)
    return scores


def _select_channels(layers, scores, pruning_ratio, encoder):
    selections = []
    for index, ((_, _, c_fc, _), score) in enumerate(zip(layers, scores)):
        width = c_fc.out_features
        if score.ndim != 1 or score.numel() != width or not torch.isfinite(score).all().item():
            raise ValueError(f"Invalid CORP importance scores for {encoder} block {index}")
        prune_count = int(width * pruning_ratio)
        if prune_count >= width:
            raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {index}")
        pruned = sorted(
            sorted(range(width), key=lambda channel: (float(score[channel]), channel))[:prune_count]
        )
        pruned_set = set(pruned)
        retained = [channel for channel in range(width) if channel not in pruned_set]
        selections.append((pruned, retained))
    return selections


def _covariance_stats(model, layers, selections, batches, encoder, batch_size, lambda_reg):
    device = next(model.parameters()).device
    statistics = []
    for (pruned, retained), (_, _, c_fc, _) in zip(selections, layers):
        if not pruned:
            statistics.append(None)
            continue
        if not retained:
            raise ValueError(f"CORP requires at least one retained {encoder} MLP channel")
        statistics.append({
            "sum_s": torch.zeros(len(retained), dtype=torch.float64),
            "sum_p": torch.zeros(len(pruned), dtype=torch.float64),
            "sum_ss": torch.zeros(len(retained), len(retained), dtype=torch.float64),
            "sum_ps": torch.zeros(len(pruned), len(retained), dtype=torch.float64),
            "count": 0,
            "retained": torch.tensor(retained, device=device, dtype=torch.long),
            "pruned": torch.tensor(pruned, device=device, dtype=torch.long),
        })
        if c_fc.out_features != len(retained) + len(pruned):
            raise ValueError(f"CORP channel selection does not match {encoder} block width")
    handles = []

    def make_hook(index):
        def capture(_module, _inputs, output):
            state = statistics[index]
            if state is None:
                return
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(f"Unexpected {encoder} MLP activation in block {index}")
            flattened = output.detach().reshape(-1, output.shape[-1]).float()
            x_s = flattened.index_select(1, state["retained"])
            x_p = flattened.index_select(1, state["pruned"])
            state["sum_s"].add_(x_s.sum(dim=0).double().cpu())
            state["sum_p"].add_(x_p.sum(dim=0).double().cpu())
            state["sum_ss"].add_((x_s.t() @ x_s).double().cpu())
            state["sum_ps"].add_((x_p.t() @ x_s).double().cpu())
            state["count"] += flattened.shape[0]
        return capture

    for index, (_, activation, _, _) in enumerate(layers):
        handles.append(activation.register_forward_hook(make_hook(index)))
    try:
        _run_batches(model, encoder, batches, batch_size)
    finally:
        for handle in handles:
            handle.remove()

    fitted = []
    for index, state in enumerate(statistics):
        if state is None:
            fitted.append(None)
            continue
        count = state["count"]
        if count == 0:
            raise ValueError(f"No CORP compensation activations were measured for {encoder} block {index}")
        mu_s = state["sum_s"] / count
        mu_p = state["sum_p"] / count
        covariance_ss = state["sum_ss"] / count - torch.outer(mu_s, mu_s)
        covariance_ps = state["sum_ps"] / count - torch.outer(mu_p, mu_s)
        covariance_ss = (covariance_ss + covariance_ss.t()) * 0.5
        regularized = covariance_ss + lambda_reg * torch.eye(
            covariance_ss.shape[0], dtype=torch.float64
        )
        coefficients = torch.linalg.solve(regularized, covariance_ps.t()).t()
        intercept = mu_p - coefficients @ mu_s
        if not torch.isfinite(coefficients).all().item() or not torch.isfinite(intercept).all().item():
            raise ValueError(f"Non-finite CORP ridge solution for {encoder} block {index}")
        fitted.append((coefficients.float(), intercept.float()))
    return fitted


def _install_compensation(layers, selections, fitted, encoder):
    for index, ((block, _, c_fc, c_proj), (pruned, retained), solution) in enumerate(
        zip(layers, selections, fitted)
    ):
        if not pruned:
            continue
        if solution is None:
            raise RuntimeError(f"Missing CORP ridge solution for {encoder} block {index}")
        coefficients, intercept = solution
        device = c_proj.weight.device
        dtype = c_proj.weight.dtype
        pruned_index = torch.tensor(pruned, device=device, dtype=torch.long)
        correction = c_proj.weight.detach().index_select(1, pruned_index)
        narrowed_fc = _narrow_linear_output(c_fc, retained)
        narrowed_proj = _narrow_linear_input(c_proj, retained)
        with torch.no_grad():
            narrowed_proj.weight.add_(
                correction @ coefficients.to(device=device, dtype=dtype)
            )
            bias = torch.zeros(c_proj.out_features, device=device, dtype=dtype)
            if c_proj.bias is not None:
                bias.copy_(c_proj.bias.detach())
            bias.add_(correction @ intercept.to(device=device, dtype=dtype))
        if narrowed_proj.bias is None:
            replacement = nn.Linear(
                narrowed_proj.in_features,
                narrowed_proj.out_features,
                bias=True,
                device=device,
                dtype=dtype,
            )
            with torch.no_grad():
                replacement.weight.copy_(narrowed_proj.weight)
                replacement.bias.copy_(bias)
            replacement.weight.requires_grad_(c_proj.weight.requires_grad)
            replacement.bias.requires_grad_(c_proj.bias.requires_grad if c_proj.bias is not None else True)
            replacement.train(c_proj.training)
            narrowed_proj = replacement
        else:
            with torch.no_grad():
                narrowed_proj.bias.copy_(bias)
        block.mlp.c_fc = narrowed_fc
        block.mlp.c_proj = narrowed_proj


def _prune_encoder(model, encoder, batches, pruning_ratio, lambda_reg, batch_size):
    transformer = model.visual.transformer if encoder == "image" else model.transformer
    layers = _mlp_layers(transformer, encoder)
    scores = _activation_energy(model, layers, batches, encoder, batch_size)
    selections = _select_channels(layers, scores, pruning_ratio, encoder)
    fitted = _covariance_stats(
        model, layers, selections, batches, encoder, batch_size, lambda_reg=lambda_reg
    )
    _install_compensation(layers, selections, fitted, encoder)


def prune_corp(
    model,
    calibration_images=None,
    class_tokens=None,
    pruning_ratio=0.25,
    prune_image=True,
    prune_text=True,
    batch_size=32,
    lambda_reg=1e-3,
):
    # Rank QuickGELU channels by activation energy times c_proj column norm.
    # Attention Q/K compensation is omitted; calibration uses a bounded-memory second pass.
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not math.isfinite(pruning_ratio) or not 0 <= pruning_ratio < 1:
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if isinstance(lambda_reg, bool) or not isinstance(lambda_reg, (int, float)):
        raise ValueError("lambda_reg must be a positive finite number")
    if not math.isfinite(lambda_reg) or lambda_reg <= 0:
        raise ValueError("lambda_reg must be a positive finite number")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("CORP pruning requires the CLIP model to reside on one device")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    image_batches = _image_batches(calibration_images) if prune_image else None
    tokens = _class_tokens(class_tokens, model) if prune_text else None
    result = copy.deepcopy(model)
    states = {name: module.training for name, module in result.named_modules()}
    try:
        result.eval()
        if prune_image:
            _prune_encoder(
                result, "image", image_batches, pruning_ratio, lambda_reg, batch_size
            )
        if prune_text:
            _prune_encoder(
                result, "text", (tokens,), pruning_ratio, lambda_reg, batch_size
            )
    finally:
        for name, module in result.named_modules():
            if name in states:
                module.training = states[name]
    return result
