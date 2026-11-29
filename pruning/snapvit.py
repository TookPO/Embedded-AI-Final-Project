import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from clip.model import CLIP, Transformer, VisionTransformer
from .baseline.l1 import _narrow_linear_input, _narrow_linear_output
from .baseline.taylor import _class_tokens


def _calibration_batches(images):
    if isinstance(images, torch.Tensor):
        batches = (images,)
    elif images is None:
        raise ValueError("calibration_images are required for SnapViT pruning")
    else:
        batches = tuple(images)
    if not batches:
        raise ValueError("calibration_images must contain at least one batch")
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
        c_proj = getattr(mlp, "c_proj", None)
        if not isinstance(c_fc, nn.Linear) or not isinstance(c_proj, nn.Linear):
            raise ValueError(
                f"Unsupported {encoder} residual block {index}: expected linear c_fc and c_proj"
            )
        if c_fc.out_features != c_proj.in_features:
            raise ValueError(f"Invalid {encoder} MLP dimensions in residual block {index}")
        layers.append((block, c_fc))
    return layers


def _image_chunks(batches, batch_size):
    return tuple(
        batch[start:start + batch_size]
        for batch in batches
        for start in range(0, batch.shape[0], batch_size)
    )


def _normalized_logits(model, images, tokens, device):
    image_features = F.normalize(model.encode_image(images.to(device)).float(), dim=-1)
    text_features = F.normalize(model.encode_text(tokens.to(device)).float(), dim=-1)
    return model.logit_scale.float().exp() * image_features @ text_features.t()


def _collect_local_scores(model, image_layers, text_layers, chunks, tokens, batch_size):
    selected = (image_layers if image_layers is not None else []) + (
        text_layers if text_layers is not None else []
    )
    weights = [layer.weight for _, layer in selected]
    totals = [torch.zeros(layer.out_features, dtype=torch.float64) for _, layer in selected]
    samples = 0
    device = next(model.parameters()).device
    tokens = tokens.to(device)

    with torch.no_grad():
        teacher_logits = [
            _normalized_logits(model, image_chunk, tokens, device).detach()
            for image_chunk in chunks
        ]

    for image_chunk, reference_logits in zip(chunks, teacher_logits):
        images = image_chunk.to(device=device, dtype=model.dtype)
        student_images = images.flip(-1)
        if image_layers is None:
            with torch.no_grad():
                image_features = F.normalize(model.encode_image(student_images).float(), dim=-1)
        else:
            image_features = F.normalize(model.encode_image(student_images).float(), dim=-1)
        if text_layers is None:
            with torch.no_grad():
                text_features = F.normalize(model.encode_text(tokens).float(), dim=-1)
        else:
            text_features = F.normalize(model.encode_text(tokens).float(), dim=-1)
        logits = model.logit_scale.float().exp() * image_features @ text_features.t()
        targets = F.softmax(reference_logits.float(), dim=-1)
        loss = -(targets * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite CLIP view-consistency loss during calibration")
        gradients = torch.autograd.grad(loss, weights, allow_unused=False)
        for total, gradient in zip(totals, gradients):
            total.add_(gradient.detach().double().square().mean(dim=1).cpu(), alpha=images.shape[0])
        samples += images.shape[0]

    if samples == 0:
        raise ValueError("No validation calibration samples were evaluated")
    scores = [total / samples for total in totals]
    image_count = len(image_layers) if image_layers is not None else 0
    return scores[:image_count], scores[image_count:]


def _select_channels(image_layers, text_layers, image_scores, text_scores, weights, ratio):
    groups = []
    if image_layers is not None:
        groups.extend(("image", index, score) for index, score in enumerate(image_scores))
    if text_layers is not None:
        groups.extend(("text", index, score) for index, score in enumerate(text_scores))
    if len(groups) != len(weights):
        raise RuntimeError("SnapViT score groups do not match the evolution vector")
    candidates = []
    total_width = sum(score.numel() for _, _, score in groups)
    target = int(total_width * ratio)
    counts = [0] * len(groups)
    for group_index, ((encoder, block_index, score), weight) in enumerate(zip(groups, weights)):
        if score.ndim != 1 or score.numel() < 1 or not torch.isfinite(score).all().item():
            raise ValueError(f"Invalid local importance scores for {encoder} block {block_index}")
        scaled = score * abs(float(weight))
        candidates.extend(
            (float(value), group_index, channel)
            for channel, value in enumerate(scaled.tolist())
        )
    removed = [[] for _ in groups]
    if target == 0:
        return groups, removed
    for _, group_index, channel in sorted(candidates, key=lambda item: (item[0], item[1], item[2])):
        if counts[group_index] >= groups[group_index][2].numel() - 1:
            continue
        removed[group_index].append(channel)
        counts[group_index] += 1
        if sum(counts) == target:
            break
    if sum(counts) != target:
        raise ValueError("Requested global pruning ratio would empty an MLP hidden layer")
    return groups, removed


def _pruned_copy(model, groups, removed):
    result = copy.deepcopy(model)
    for (encoder, block_index, score), channels in zip(groups, removed):
        if not channels:
            continue
        transformer = result.visual.transformer if encoder == "image" else result.transformer
        block = transformer.resblocks[block_index]
        width = block.mlp.c_fc.out_features
        removed_set = set(channels)
        retained = [index for index in range(width) if index not in removed_set]
        block.mlp.c_fc = _narrow_linear_output(block.mlp.c_fc, retained)
        block.mlp.c_proj = _narrow_linear_input(block.mlp.c_proj, retained)
    return result


def _fitness(model, chunks, tokens, references, device):
    with torch.no_grad():
        values = []
        for images, target in zip(chunks, references):
            logits = _normalized_logits(model, images, tokens, device).float()
            values.append(F.cosine_similarity(logits, target.float(), dim=-1).mean())
        return 1.0 - torch.stack(values).mean().item()


def _xnes(fitness, dimensions, iterations, population_size, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mean = torch.ones(dimensions, dtype=torch.float64)
    transform = torch.eye(dimensions, dtype=torch.float64)
    best_solution = mean.clone()
    best_fitness = fitness(best_solution.tolist())
    rank_weights = torch.clamp(
        math.log(population_size / 2.0 + 1.0)
        - torch.log(torch.arange(1, population_size + 1, dtype=torch.float64)),
        min=0.0,
    )
    rank_weights /= rank_weights.sum()
    utilities = rank_weights - 1.0 / population_size
    eta_mean = 1.0
    eta_cov = (3.0 / 5.0) * (3.0 + math.log(dimensions)) / (
        dimensions * math.sqrt(dimensions)
    )

    for _ in range(iterations):
        noise = torch.randn(population_size, dimensions, generator=generator, dtype=torch.float64)
        population = (mean + noise @ transform.t()).clamp(0.0, 2.0)
        costs = [fitness(candidate.tolist()) for candidate in population]
        order = sorted(range(population_size), key=lambda index: (costs[index], index))
        if costs[order[0]] < best_fitness:
            best_fitness = costs[order[0]]
            best_solution = population[order[0]].clone()
        ranked_utilities = torch.zeros_like(utilities)
        ranked_utilities[torch.tensor(order)] = utilities
        mean_gradient = (ranked_utilities[:, None] * noise).sum(dim=0)
        covariance_gradient = torch.einsum(
            "n,ni,nj->ij", ranked_utilities, noise, noise
        ) - ranked_utilities.sum() * torch.eye(dimensions, dtype=torch.float64)
        covariance_gradient = (covariance_gradient + covariance_gradient.t()) * 0.5
        mean = (mean + eta_mean * (transform @ mean_gradient)).clamp(0.0, 2.0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance_gradient)
        # Bound the matrix exponential to keep small-sample covariance updates stable.
        scales = torch.exp((eta_cov * eigenvalues * 0.5).clamp(-2.0, 2.0))
        transform = transform @ (eigenvectors @ torch.diag(scales) @ eigenvectors.t())

    candidate = mean.clamp(0.0, 2.0)
    final_fitness = fitness(candidate.tolist())
    if final_fitness < best_fitness:
        best_solution = candidate
    return best_solution.tolist()


def prune_snapvit(
    model,
    calibration_images,
    class_tokens,
    pruning_ratio=0.25,
    prune_image=True,
    prune_text=True,
    batch_size=32,
    evolution_steps=8,
    population_size=8,
    optimization_ratios=None,
    seed=42,
):
    # Estimate squared-gradient channel scores and learn cross-block weights with xNES.
    # CLIP uses flipped-view zero-shot consistency instead of the paper's DINO multi-crop loss.
    # Fitness uses CLIP-logit cosine similarity instead of PCA-compressed vision embeddings.
    if isinstance(pruning_ratio, bool) or not isinstance(pruning_ratio, (int, float)):
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not math.isfinite(pruning_ratio) or not 0 <= pruning_ratio < 1:
        raise ValueError("pruning_ratio must be a finite number in [0, 1)")
    if not isinstance(prune_image, bool) or not isinstance(prune_text, bool):
        raise ValueError("prune_image and prune_text must be booleans")
    if not prune_image and not prune_text:
        raise ValueError("At least one of prune_image or prune_text must be enabled")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(evolution_steps, bool) or not isinstance(evolution_steps, int) or evolution_steps < 1:
        raise ValueError("evolution_steps must be a positive integer")
    if isinstance(population_size, bool) or not isinstance(population_size, int) or population_size < 2:
        raise ValueError("population_size must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not isinstance(model, CLIP) or not isinstance(model.visual, VisionTransformer):
        raise ValueError("Only non-JIT OpenAI CLIP models with ViT image encoders are supported")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("SnapViT pruning requires the CLIP model to reside on one device")
    if pruning_ratio == 0:
        return copy.deepcopy(model)

    image_batches = _calibration_batches(calibration_images)
    tokens = _class_tokens(class_tokens, model)
    ratios = (pruning_ratio,) if optimization_ratios is None else tuple(optimization_ratios)
    if not ratios or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 <= value < 1
        for value in ratios
    ):
        raise ValueError("optimization_ratios must be non-empty finite values in [0, 1)")

    result = copy.deepcopy(model)
    states = [(module, module.training) for module in result.modules()]
    try:
        result.eval()
        image_layers = _mlp_layers(result.visual.transformer, "image") if prune_image else None
        text_layers = _mlp_layers(result.transformer, "text") if prune_text else None
        chunks = _image_chunks(image_batches, batch_size)
        image_scores, text_scores = _collect_local_scores(
            result, image_layers, text_layers, chunks, tokens, batch_size
        )
        device = next(result.parameters()).device
        with torch.no_grad():
            references = [
                _normalized_logits(result, images, tokens, device).detach()
                for images in chunks
            ]

        def candidate_fitness(block_weights):
            losses = []
            for ratio in ratios:
                groups, removed = _select_channels(
                    image_layers, text_layers, image_scores, text_scores, block_weights, ratio
                )
                candidate = _pruned_copy(result, groups, removed).eval()
                losses.append(_fitness(candidate, chunks, tokens, references, device))
            return sum(losses) / len(losses)

        groups_count = (len(image_layers) if image_layers is not None else 0) + (
            len(text_layers) if text_layers is not None else 0
        )
        if groups_count > 1:
            block_weights = _xnes(
                candidate_fitness, groups_count, evolution_steps, population_size, seed
            )
        else:
            block_weights = [1.0]
        final_groups, final_removed = _select_channels(
            image_layers,
            text_layers,
            image_scores,
            text_scores,
            block_weights,
            pruning_ratio,
        )
    finally:
        for module, training in reversed(states):
            module.training = training

    return _pruned_copy(result, final_groups, final_removed)
