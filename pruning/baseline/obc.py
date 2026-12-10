"""Optimal Brain Compression (OBC) structured MLP pruning for OpenAI CLIP ViT."""

import copy
import math

import torch
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .l1 import _narrow_linear_input, _narrow_linear_output
from .taylor import _class_tokens


class _StopForward(Exception):
    """Raised by the capture hook once the target block's input has been recorded."""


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


def _check_mlp_layers(transformer, encoder):
    if not isinstance(transformer, Transformer) or len(transformer.resblocks) == 0:
        raise ValueError(f"{encoder} encoder must contain CLIP Transformer residual blocks")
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


def _layer_hessian(model, block, encoder, batches, batch_size):
    """Return H = X^T X / N for the inputs X of ``block.mlp.c_proj`` (float64, CPU)."""
    width = block.mlp.c_proj.in_features
    state = {"sum": torch.zeros(width, width, dtype=torch.float64), "count": 0}

    def capture(_module, inputs):
        values = inputs[0] if inputs else None
        if not isinstance(values, torch.Tensor) or values.shape[-1] != width:
            raise RuntimeError(f"Unexpected {encoder} c_proj input while collecting the OBC Hessian")
        flattened = values.detach().reshape(-1, width).float()
        state["sum"].add_((flattened.t() @ flattened).double().cpu())
        state["count"] += flattened.shape[0]
        # Later blocks are not needed for this layer's Hessian.
        raise _StopForward

    device = next(model.parameters()).device
    handle = block.mlp.c_proj.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for batch in batches:
                for start in range(0, batch.shape[0], batch_size):
                    chunk = batch[start:start + batch_size].to(device)
                    try:
                        if encoder == "image":
                            model.encode_image(chunk)
                        else:
                            model.encode_text(chunk)
                    except _StopForward:
                        pass
    finally:
        handle.remove()
    if state["count"] == 0:
        raise ValueError(f"No {encoder} MLP activations were measured for the OBC Hessian")
    return state["sum"] / state["count"]


def _obc_remove_columns(weight, hessian, prune_count, percdamp):
    """Greedy structured OBS over input columns, as in OBC's ExactOBS.

    ``weight`` is [out, in] and every row shares the Hessian ``hessian`` [in, in].
    Removing column q costs sum_i W[i, q]^2 / Hinv[q, q]; the remaining weights are
    updated by -W[:, q] Hinv[q, :] / Hinv[q, q], and Hinv is downdated with the
    same Gaussian elimination step so the next choice is exact for the reduced layer.
    """
    width = hessian.shape[0]
    hessian = (hessian + hessian.t()) * 0.5
    hessian = hessian.clone()
    dead = hessian.diagonal() == 0
    hessian[dead, dead] = 1.0
    weight = weight.clone()
    weight[:, dead] = 0.0
    damp = percdamp * hessian.diagonal().mean()
    hessian.diagonal().add_(damp)
    h_inv = torch.cholesky_inverse(torch.linalg.cholesky(hessian))

    available = torch.ones(width, dtype=torch.bool, device=weight.device)
    removed = []
    for _ in range(prune_count):
        diagonal = h_inv.diagonal()
        scores = weight.square().sum(dim=0) / diagonal
        scores = torch.where(available, scores, torch.full_like(scores, math.inf))
        index = int(scores.argmin().item())
        pivot = h_inv[index, index]
        row = h_inv[index, :].clone()
        weight.sub_(torch.outer(weight[:, index], row / pivot))
        h_inv.sub_(torch.outer(h_inv[:, index], row / pivot))
        weight[:, index] = 0.0
        h_inv[index, :] = 0.0
        h_inv[:, index] = 0.0
        h_inv[index, index] = 1.0
        available[index] = False
        removed.append(index)
    if not torch.isfinite(weight).all().item():
        raise ValueError("Non-finite OBC weight update")
    return removed, weight


def _prune_block(block, hessian, pruning_ratio, percdamp, encoder, block_index):
    c_fc = block.mlp.c_fc
    c_proj = block.mlp.c_proj
    width = c_fc.out_features
    prune_count = int(width * pruning_ratio)
    if prune_count == 0:
        return
    if prune_count >= width:
        raise ValueError(f"Pruning ratio empties the {encoder} MLP hidden layer in block {block_index}")
    # float64 solve: on CUDA when available (MPS has no float64), else on CPU.
    device = c_proj.weight.device if c_proj.weight.device.type == "cuda" else torch.device("cpu")
    weight = c_proj.weight.detach().to(device=device, dtype=torch.float64)
    removed, updated = _obc_remove_columns(
        weight, hessian.to(device), prune_count, percdamp
    )
    removed_set = set(removed)
    retained = [channel for channel in range(width) if channel not in removed_set]
    narrowed_fc = _narrow_linear_output(c_fc, retained)
    narrowed_proj = _narrow_linear_input(c_proj, retained)
    retained_index = torch.tensor(retained, dtype=torch.long, device=updated.device)
    with torch.no_grad():
        narrowed_proj.weight.copy_(
            updated.index_select(1, retained_index).to(
                device=narrowed_proj.weight.device, dtype=narrowed_proj.weight.dtype
            )
        )
    block.mlp.c_fc = narrowed_fc
    block.mlp.c_proj = narrowed_proj


def _prune_encoder(model, encoder, batches, pruning_ratio, percdamp, batch_size):
    transformer = model.visual.transformer if encoder == "image" else model.transformer
    _check_mlp_layers(transformer, encoder)
    # Sequential, as in OBC: each layer's Hessian is measured on the model whose
    # earlier blocks are already pruned and compensated.
    for block_index, block in enumerate(transformer.resblocks):
        hessian = _layer_hessian(model, block, encoder, batches, batch_size)
        _prune_block(block, hessian, pruning_ratio, percdamp, encoder, block_index)


def prune_obc(
    model,
    calibration_images=None,
    class_tokens=None,
    pruning_ratio=0.25,
    prune_image=True,
    prune_text=True,
    batch_size=32,
    percdamp=0.01,
):
    """Return a copied CLIP ViT with OBC structured MLP pruning.

    Follows Frantar & Alistarh, ``Optimal Brain Compression: A Framework for
    Accurate Post-Training Quantization and Pruning`` (NeurIPS 2022,
    arXiv 2208.11580). OBC solves the layer-wise problem
    min ||W X - W_hat X||^2 with the Hessian H = X X^T and applies the Optimal
    Brain Surgeon rule greedily: remove the weight with the smallest
    w^2 / [H^-1]_qq, update the remaining weights by -w / [H^-1]_qq * H^-1[q, :],
    then downdate H^-1 by one Gaussian elimination step (ExactOBS).

    CLIP adaptation: MLP hidden channels are pruned structurally, so a removed
    channel is a whole input column of ``c_proj`` shared by every output row;
    the column's cost is the row-summed OBS cost and the OBS update is applied to
    all rows at once (the paper's block/structured OBS case with shared H). The
    matching ``c_fc`` output rows are dropped. Blocks are processed sequentially
    and each Hessian is measured on the partially pruned model. ``percdamp``
    adds ``percdamp * mean(diag(H))`` to the Hessian diagonal for stability.
    The bias is not compensated, matching OBC; CORP's mean-based intercept is not used.
    ``pruning_ratio`` is the removed fraction; ``int(width * ratio)`` channels per block.
    Attention layers are not pruned and no fine-tuning is done.
    """
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not math.isfinite(pruning_ratio) or not 0 <= pruning_ratio < 1:
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if isinstance(percdamp, bool) or not isinstance(percdamp, (int, float)):
        raise ValueError("percdamp must be a positive finite number")
    if not math.isfinite(percdamp) or percdamp <= 0:
        raise ValueError("percdamp must be a positive finite number")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("OBC pruning requires the CLIP model to reside on one device")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    image_batches = _image_batches(calibration_images) if prune_image else None
    tokens = _class_tokens(class_tokens, model) if prune_text else None
    result = copy.deepcopy(model)
    states = {name: module.training for name, module in result.named_modules()}
    try:
        result.eval()
        if prune_image:
            _prune_encoder(result, "image", image_batches, pruning_ratio, percdamp, batch_size)
        if prune_text:
            _prune_encoder(result, "text", (tokens,), pruning_ratio, percdamp, batch_size)
    finally:
        for name, module in result.named_modules():
            if name in states:
                module.training = states[name]
    return result
