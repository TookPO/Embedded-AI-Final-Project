import hashlib
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

import clip
from clip.clip import _transform
from pruning.apoz import prune_apoz
from pruning.corp import prune_corp
from pruning.snapvit import prune_snapvit
from quant.activation_quant import (
    ReconstructionNonFiniteError,
    recalibrate_clip_activations,
    requantize_corp_projection_weights,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)
from quant.aphq_vit import quantize_aphq_vit
from quant.baseline.rtn import quantize_rtn
from quant.fima_q import quantize_fima_q
from quant.ls_vit import quantize_ls_vit


COMBINATIONS = (
    ("SnapViT", "APHQ-ViT"),
    ("SnapViT", "FIMA-Q"),
    ("SnapViT", "LS-ViT"),
    ("CORP", "APHQ-ViT"),
    ("CORP", "FIMA-Q"),
    ("CORP", "LS-ViT"),
)

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

SCHEMA_VERSION = 2


def _json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(project_root):
    paths = (
        "clip/clip.py",
        "clip/model.py",
        "pruning/apoz.py",
        "pruning/corp.py",
        "pruning/snapvit.py",
        "pruning/baseline/l1.py",
        "quant/activation_quant.py",
        "quant/baseline/rtn.py",
        "quant/aphq_vit.py",
        "quant/fima_q.py",
        "quant/ls_vit.py",
        "caching/combination_runner.py",
    )
    return {
        path: _file_hash(project_root / path)
        for path in paths
    }


def _model_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _save_payload(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return _file_hash(path)


def _rng_state():
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def _seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_payload(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def _load_or_create_base(cache_root, model_name, device, code_fingerprint, runtime_fingerprint):
    model_key = model_name.replace("/", "_").replace("@", "_")
    code_key = _json_hash({
        "code": code_fingerprint,
        "runtime": runtime_fingerprint,
    })[:16]
    directory = Path(cache_root) / "base" / f"{model_key}-{code_key}"
    model_path = directory / "base_model.pt"
    metadata_path = directory / "base_model.json"
    if model_path.exists() or metadata_path.exists():
        if not model_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"Incomplete base-model cache at {directory}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("model_name") != model_name
            or metadata.get("code_fingerprint") != code_fingerprint
            or metadata.get("runtime_fingerprint") != runtime_fingerprint
        ):
            raise ValueError(f"Base-model cache metadata mismatch at {directory}")
        if metadata.get("model_sha256") != _file_hash(model_path):
            raise ValueError(f"Base-model cache checksum mismatch at {model_path}")
        payload = _load_payload(model_path, device)
        model = payload.get("model")
        if not isinstance(model, torch.nn.Module):
            raise ValueError(f"Invalid model object in {model_path}")
        model = model.to(device).eval()
        return (
            model,
            metadata["weights_fingerprint"],
            _transform(model.visual.input_resolution),
        )

    model, preprocess = clip.load(model_name, device="cpu", jit=False)
    model = model.float().to(device).eval()
    weights_fingerprint = _model_fingerprint(model)
    model_sha = _save_payload(model_path, {"model": model})
    _atomic_json(metadata_path, {
        "schema_version": SCHEMA_VERSION,
        "model_name": model_name,
        "code_fingerprint": code_fingerprint,
        "runtime_fingerprint": runtime_fingerprint,
        "weights_fingerprint": weights_fingerprint,
        "model_sha256": model_sha,
    })
    return model, weights_fingerprint, preprocess


def _class_balanced_indices(dataset, samples_per_class, seed):
    grouped = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        grouped[label].append(index)
    if any(len(indices) < samples_per_class for indices in grouped):
        raise ValueError(
            f"Each class needs at least {samples_per_class} samples in {dataset.root}"
        )
    selected = []
    for label, indices in enumerate(grouped):
        generator = random.Random(seed + label)
        selected.extend(generator.sample(indices, samples_per_class))
    return sorted(selected)


def _class_balanced_total_indices(dataset, total, seed):
    """Select an exact total and report the seed-determined class allocation."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("total must be a positive integer")
    if not dataset.classes:
        raise ValueError("The dataset must contain at least one class")
    grouped = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        grouped[label].append(index)
    base, remainder = divmod(total, len(grouped))
    extra_labels = set(random.Random(seed).sample(range(len(grouped)), remainder))
    allocation = {
        name: base + (label in extra_labels)
        for label, name in enumerate(dataset.classes)
    }
    selected = []
    for label, (name, indices) in enumerate(zip(dataset.classes, grouped)):
        count = allocation[name]
        if len(indices) < count:
            raise ValueError(f"Class {name} needs at least {count} samples in {dataset.root}")
        selected.extend(random.Random(seed + label).sample(indices, count))
    return sorted(selected), allocation


def _subset_identity(dataset, indices, split, samples_per_class, seed, transform_name):
    samples = []
    root = Path(dataset.root)
    for index in indices:
        path, label = dataset.samples[index]
        file_path = Path(path)
        stat = file_path.stat()
        samples.append({
            "path": file_path.relative_to(root).as_posix(),
            "label": int(label),
            "size": stat.st_size,
            "sha256": _file_hash(file_path),
        })
    manifest = {
        "dataset": "CINIC-10",
        "split": split,
        "classes": list(dataset.classes),
        "samples_per_class": samples_per_class,
        "seed": seed,
        "transform": transform_name,
        "samples": samples,
    }
    return _json_hash(manifest), manifest


def _replace_overlapping_calibration(dataset, indices, manifest, evaluation_hashes, seed):
    selected = set(indices)
    grouped_overlaps = [[] for _ in dataset.classes]
    for index, sample in zip(indices, manifest["samples"]):
        if sample["sha256"] in evaluation_hashes:
            grouped_overlaps[sample["label"]].append((index, sample))
    replacements = []
    rejected_candidates = 0
    root = Path(dataset.root)
    for label, overlaps in enumerate(grouped_overlaps):
        if not overlaps:
            continue
        candidates = [
            index for index, (_, candidate_label) in enumerate(dataset.samples)
            if candidate_label == label and index not in selected
        ]
        random.Random(seed + label).shuffle(candidates)
        accepted = []
        for index in candidates:
            path, _ = dataset.samples[index]
            digest = _file_hash(path)
            if digest in evaluation_hashes:
                rejected_candidates += 1
                continue
            accepted.append((index, path, digest))
            if len(accepted) == len(overlaps):
                break
        if len(accepted) < len(overlaps):
            raise ValueError(
                f"Cannot replace {len(overlaps)} overlapping calibration samples in "
                f"valid class {dataset.classes[label]}: only {len(accepted)} unused "
                "candidates do not overlap the selected test files. "
                "Evaluation and dataset files were not changed."
            )
        for (old_index, old_sample), (new_index, path, digest) in zip(overlaps, accepted):
            selected.remove(old_index)
            selected.add(new_index)
            replacements.append({
                "class": dataset.classes[label],
                "label": label,
                "removed_path": old_sample["path"],
                "removed_sha256": old_sample["sha256"],
                "replacement_path": Path(path).relative_to(root).as_posix(),
                "replacement_sha256": digest,
            })
    return sorted(selected), {
        "policy": "replace selected valid/test byte duplicates within the same valid class",
        "seed": seed,
        "initial_overlapping_sample_count": len(replacements),
        "initial_overlapping_unique_hash_count": len({
            sample["removed_sha256"] for sample in replacements
        }),
        "rejected_replacement_candidate_count": rejected_candidates,
        "replacements": replacements,
    }


def _loader(dataset, indices, batch_size, workers):
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def _prepare_balanced_valid_subset(dataset, total, seed, transform_name,
                                   evaluation_hashes, evaluation_id, batch_size, workers):
    indices, allocation = _class_balanced_total_indices(dataset, total, seed)
    subset_id, manifest = _subset_identity(
        dataset, indices, "valid", allocation, seed, transform_name
    )
    indices, audit = _replace_overlapping_calibration(
        dataset, indices, manifest, evaluation_hashes, seed
    )
    count = audit["initial_overlapping_sample_count"]
    if count:
        subset_id, manifest = _subset_identity(
            dataset, indices, "valid", allocation, seed, transform_name
        )
    audit["evaluation_subset_id"] = evaluation_id
    manifest["sampling"] = {
        "total_samples": total,
        "class_counts": allocation,
        "remainder_policy": "seeded random selection of classes",
        "seed": seed,
    }
    manifest["overlap_replacement"] = audit
    subset_id = _json_hash(manifest)
    if {sample["sha256"] for sample in manifest["samples"]} & evaluation_hashes:
        raise ValueError("CINIC-10 valid and evaluation subsets contain identical image files")
    images = tuple(
        batch.cpu() for batch, _ in _loader(dataset, indices, batch_size, workers)
    )
    return images, subset_id, manifest, audit


def _prepare_official_dataset(data_root, preprocess, seed, config):
    root = Path(data_root).expanduser().resolve()
    valid_root, test_root = root / "valid", root / "test"
    if not valid_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            f"Expected extracted CINIC-10 valid and test folders at {root}"
        )
    valid = ImageFolder(valid_root, transform=preprocess)
    test = ImageFolder(test_root, transform=preprocess)
    if tuple(valid.classes) != CIFAR10_CLASSES or tuple(test.classes) != CIFAR10_CLASSES:
        raise ValueError("Unexpected CINIC-10 class order in valid or test split")
    evaluation_indices = _class_balanced_indices(
        test, config["evaluation_per_class"], seed + 100_000
    )
    transform_name = str(preprocess)
    evaluation_id, evaluation_manifest = _subset_identity(
        test, evaluation_indices, "test", config["evaluation_per_class"],
        seed + 100_000, transform_name,
    )
    evaluation_hashes = {sample["sha256"] for sample in evaluation_manifest["samples"]}
    subsets = {}
    for name, total in (("calibration", 128), ("optimization", 1024)):
        images, subset_id, manifest, audit = _prepare_balanced_valid_subset(
            valid, total, seed, transform_name, evaluation_hashes, evaluation_id,
            config["calibration_batch_size"], config["workers"],
        )
        subsets[name] = (images, subset_id, manifest)
        print(
            f"CINIC-10 {name}: valid {total} images; "
            f"class counts={manifest['sampling']['class_counts']}; "
            f"test-byte-overlap replacements={audit['initial_overlapping_sample_count']}"
        )
    tokens = clip.tokenize([f"a photo of a {name}" for name in CIFAR10_CLASSES])
    subset_manifest = {
        "calibration_id": subsets["calibration"][1],
        "calibration_manifest": subsets["calibration"][2],
        "optimization_id": subsets["optimization"][1],
        "optimization_manifest": subsets["optimization"][2],
        "evaluation_id": evaluation_id,
        "evaluation_manifest": evaluation_manifest,
        "class_tokens_sha256": hashlib.sha256(tokens.contiguous().numpy().tobytes()).hexdigest(),
    }
    return (
        subsets["calibration"][0], subsets["optimization"][0], tokens,
        _loader(test, evaluation_indices, config["evaluation_batch_size"], config["workers"]),
        subset_manifest,
    )


def _prepare_dataset(data_root, preprocess, seed, config):
    root = Path(data_root).expanduser().resolve()
    valid_root = root / "valid"
    test_root = root / "test"
    if not valid_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            "Expected extracted CINIC-10 folders at "
            f"{valid_root} and {test_root}; place the official valid/test splits there."
        )
    calibration_set = ImageFolder(valid_root, transform=preprocess)
    evaluation_set = ImageFolder(test_root, transform=preprocess)
    if tuple(calibration_set.classes) != CIFAR10_CLASSES:
        raise ValueError(
            f"Unexpected CINIC-10 class order in valid split: {calibration_set.classes}"
        )
    if tuple(evaluation_set.classes) != CIFAR10_CLASSES:
        raise ValueError(
            f"Unexpected CINIC-10 class order in test split: {evaluation_set.classes}"
        )

    calibration_indices = _class_balanced_indices(
        calibration_set, config["calibration_per_class"], seed
    )
    evaluation_indices = _class_balanced_indices(
        evaluation_set, config["evaluation_per_class"], seed + 100_000
    )
    transform_name = str(preprocess)
    calibration_id, calibration_manifest = _subset_identity(
        calibration_set,
        calibration_indices,
        "valid",
        config["calibration_per_class"],
        seed,
        transform_name,
    )
    evaluation_id, evaluation_manifest = _subset_identity(
        evaluation_set,
        evaluation_indices,
        "test",
        config["evaluation_per_class"],
        seed + 100_000,
        transform_name,
    )
    evaluation_hashes = {
        sample["sha256"] for sample in evaluation_manifest["samples"]
    }
    calibration_indices, overlap_audit = _replace_overlapping_calibration(
        calibration_set, calibration_indices, calibration_manifest, evaluation_hashes, seed
    )
    replacement_count = overlap_audit["initial_overlapping_sample_count"]
    if replacement_count:
        calibration_id, calibration_manifest = _subset_identity(
            calibration_set,
            calibration_indices,
            "valid",
            config["calibration_per_class"],
            seed,
            transform_name,
        )
        overlap_audit["evaluation_subset_id"] = evaluation_id
        calibration_manifest["overlap_replacement"] = overlap_audit
        calibration_id = _json_hash(calibration_manifest)
    print(
        f"CINIC-10 calibration/test byte overlap: {replacement_count} selected valid "
        f"samples replaced ({overlap_audit['initial_overlapping_unique_hash_count']} "
        "unique hashes); selected test files are unchanged. "
        "SHA-256 equality alone does not establish the dataset/extraction cause."
    )
    for label, name in enumerate(calibration_set.classes):
        count = sum(item["label"] == label for item in overlap_audit["replacements"])
        if count:
            print(f"  valid/{name}: replaced {count} calibration samples within the same class")
    calibration_hashes = {
        sample["sha256"] for sample in calibration_manifest["samples"]
    }
    if calibration_hashes & evaluation_hashes:
        raise ValueError("CINIC-10 calibration and evaluation subsets contain identical image files")
    calibration_loader = _loader(
        calibration_set,
        calibration_indices,
        config["calibration_batch_size"],
        config["workers"],
    )
    evaluation_loader = _loader(
        evaluation_set,
        evaluation_indices,
        config["evaluation_batch_size"],
        config["workers"],
    )
    calibration_images = tuple(
        images.cpu() for images, _ in calibration_loader
    )
    tokens = clip.tokenize([f"a photo of a {name}" for name in CIFAR10_CLASSES])
    subset_manifest = {
        "calibration_id": calibration_id,
        "evaluation_id": evaluation_id,
        "calibration_manifest": calibration_manifest,
        "evaluation_manifest": evaluation_manifest,
        "class_tokens_sha256": hashlib.sha256(
            tokens.contiguous().numpy().tobytes()
        ).hexdigest(),
    }
    return calibration_images, tokens, evaluation_loader, subset_manifest


def _run_pruner(name, model, images, tokens, config):
    selection = config["pruning_options"].get(name, {})
    options = {
        "pruning_ratio": config["pruning_ratio"],
        "prune_image": selection.get("prune_image", True),
        "prune_text": selection.get("prune_text", True),
        "batch_size": config["method_batch_size"],
    }
    if name == "SnapViT":
        return prune_snapvit(
            model,
            calibration_images=images,
            class_tokens=tokens,
            evolution_steps=config["snapvit_evolution_steps"],
            population_size=config["snapvit_population_size"],
            seed=config["seed"],
            **options,
        )
    if name == "CORP":
        return prune_corp(
            model,
            calibration_images=images,
            class_tokens=tokens,
            lambda_reg=config["corp_lambda_reg"],
            **options,
        )
    if name == "APoZ":
        return prune_apoz(
            model,
            calibration_images=images,
            class_tokens=tokens,
            **options,
        )
    raise ValueError(f"Unknown pruning method: {name}")


def _run_quantizer(name, model, images, optimization_images, tokens, config):
    selection = config["quantization_options"][name]
    options = {
        "weight_bits": config["weight_bits"],
        "activation_bits": config["activation_bits"],
        "optimization_images": optimization_images,
        "quantize_image": selection["quantize_image"],
        "quantize_text": selection["quantize_text"],
        "iterations": config["quant_iterations"],
        "batch_size": config["method_batch_size"],
    }
    if name == "APHQ-ViT":
        return quantize_aphq_vit(
            model,
            calibration_images=images,
            calibration_tokens=tokens,
            **options,
        )
    if name == "FIMA-Q":
        return quantize_fima_q(
            model,
            calibration_images=images,
            calibration_tokens=tokens,
            rank=config["fima_rank"],
            **options,
        )
    if name == "LS-ViT":
        return quantize_ls_vit(
            model,
            calibration_images=images,
            calibration_tokens=tokens,
            **options,
        )
    raise ValueError(f"Unknown quantization method: {name}")


def _quantization_scopes(method, *, quantize_image=True, quantize_text=True):
    if method in ("APHQ-ViT", "FIMA-Q", "LS-ViT"):
        suffixes = (
            "attn.in_proj_weight",
            "attn.out_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        )
        image_paths = ("visual.conv1.weight", "visual.proj") + tuple(
            f"visual.transformer.resblocks[*].{suffix}" for suffix in suffixes
        )
        text_paths = ("text_projection",) + tuple(
            f"transformer.resblocks[*].{suffix}" for suffix in suffixes
        )
    else:
        raise ValueError(f"Unknown quantization method: {method}")
    return {
        "image": image_paths if quantize_image else (),
        "text": text_paths if quantize_text else (),
    }


def _verify_fp32_text_preserved(model, baseline):
    def text_modules(value):
        return {
            name: type(module) for name, module in value.named_modules()
            if name and name != "visual" and not name.startswith("visual.")
        }

    if text_modules(model) != text_modules(baseline):
        raise ValueError("FP32 text encoder module structure changed")
    reference = {
        name: tensor for name, tensor in baseline.state_dict().items()
        if not name.startswith("visual.")
    }
    current = {
        name: tensor for name, tensor in model.state_dict().items()
        if not name.startswith("visual.")
    }
    if current.keys() != reference.keys():
        raise ValueError("FP32 text encoder state keys changed")
    for name, tensor in current.items():
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f"Text encoder tensor is not FP32: {name}")
        if tensor.dtype != reference[name].dtype or not torch.equal(tensor, reference[name]):
            raise ValueError(f"FP32 text encoder tensor changed: {name}")
    return {"dtype": "torch.float32", "unchanged": True, "quantizers": 0}


def _verify_corp_mlp_selection(model, baseline, config):
    options = config["pruning_options"]["CORP"]
    for encoder, current, original in (
        ("image", model.visual.transformer, baseline.visual.transformer),
        ("text", model.transformer, baseline.transformer),
    ):
        if len(current.resblocks) != len(original.resblocks):
            raise ValueError(f"CORP changed the {encoder} block count")
        for index, (block, source) in enumerate(zip(current.resblocks, original.resblocks)):
            width = source.mlp.c_fc.out_features
            removed = int(width * config["pruning_ratio"]) if options[f"prune_{encoder}"] else 0
            if (block.mlp.c_fc.out_features != width - removed
                    or block.mlp.c_proj.in_features != width - removed):
                raise ValueError(f"Unexpected CORP MLP width for {encoder} block {index}")


def _final_quantization_grid_status(order, pruning_method, pruning_ratio):
    if order == "pruning_then_quant":
        return "Quantization follows pruning; targeted weights finish on the method's fake-quant grid."
    if pruning_method == "CORP" and pruning_ratio > 0:
        return (
            "CORP-compensated c_proj weights are requantized on their saved grid; "
            "activation scales are recalibrated on validation data."
        )
    return (
        "Post-quantization pruning only selects/slices weights; retained targeted "
        "weights remain on the fake-quant grid; activation scales are recalibrated."
    )


def _mlp_parameters(model):
    parameters = []
    counts = {"image": 0, "text": 0}
    for encoder, transformer in (
        ("image", model.visual.transformer),
        ("text", model.transformer),
    ):
        for block in transformer.resblocks:
            mlp = block.mlp
            counts[encoder] += mlp.c_fc.out_features
            parameters.extend(parameter for parameter in mlp.c_fc.parameters())
            parameters.extend(parameter for parameter in mlp.c_proj.parameters())
    return parameters, counts


def _state_dict_size(model, temporary_root):
    with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
        path = Path(directory) / "state_dict.pt"
        torch.save(model.state_dict(), path)
        return path.stat().st_size


def _accuracy(model, loader, tokens, device):
    model.eval()
    tokens = tokens.to(device=device, dtype=torch.long)
    with torch.no_grad():
        text_features = F.normalize(model.encode_text(tokens).float(), dim=-1)
        correct = 0
        total = 0
        for images, labels in loader:
            images = images.to(device=device, dtype=model.dtype, non_blocking=True)
            image_features = F.normalize(model.encode_image(images).float(), dim=-1)
            logits = model.logit_scale.float().exp() * image_features @ text_features.t()
            correct += (logits.argmax(dim=-1).cpu() == labels).sum().item()
            total += labels.numel()
    if total == 0:
        raise ValueError("Evaluation subset is empty")
    return 100.0 * correct / total


def _latency_and_peak(model, loader, config, device):
    images, _ = next(iter(loader))
    images = images.to(device=device, dtype=model.dtype, non_blocking=True)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(config["warmup"]):
            model.encode_image(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(config["trials"]):
            start = time.perf_counter()
            model.encode_image(images)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else None
    )
    return statistics.median(timings), sum(timings), peak_mb, tuple(images.shape)


def _metrics(model, baseline, loader, tokens, device, config, cache_root, labels):
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    dtype_counts = {}
    for parameter in model.parameters():
        key = str(parameter.dtype)
        dtype_counts[key] = dtype_counts.get(key, 0) + parameter.numel()
    target_parameters, retained_neurons = _mlp_parameters(model)
    _, original_neurons = _mlp_parameters(baseline)
    target_count = sum(parameter.numel() for parameter in target_parameters)
    target_zeros = sum(
        torch.count_nonzero(parameter.detach() == 0).item()
        for parameter in target_parameters
    )
    all_zeros = sum(
        torch.count_nonzero(parameter.detach() == 0).item()
        for parameter in model.parameters()
    )
    file_size = _state_dict_size(model, cache_root)
    original_file_size = (
        file_size if model is baseline else _state_dict_size(baseline, cache_root)
    )
    image_latency, trials_sum, peak_mb, input_shape = _latency_and_peak(
        model, loader, config, device
    )
    accuracy = _accuracy(model, loader, tokens, device)
    return {
        "label": labels["label"],
        "status": "complete",
        "Top-1 accuracy (%)": accuracy,
        "Parameter count": parameter_count,
        "Parameter bytes": parameter_bytes,
        "state_dict file size (bytes)": file_size,
        "File ratio original/model (x)": original_file_size / file_size,
        "Target sparsity (zero/total)": {
            "zeros": target_zeros,
            "total": target_count,
            "percent": 100.0 * target_zeros / target_count if target_count else 0.0,
        },
        "All sparsity (zero/total)": {
            "zeros": all_zeros,
            "total": parameter_count,
            "percent": 100.0 * all_zeros / parameter_count if parameter_count else 0.0,
        },
        "Parameter dtype counts": dtype_counts,
        "Image weight setting": labels["image_weight_setting"],
        "Text weight setting": labels["text_weight_setting"],
        "Quantization module scope": labels["quantization_module_scope"],
        "Final fake-quant grid status": labels["final_fake_quant_grid_status"],
        "Activation setting": labels.get("activation_setting", "not quantized"),
        "Run quantization precision": {
            "weight_bits": config["weight_bits"],
            "activation_bits": config["activation_bits"],
            **labels.get("quantization_encoder_scope", {}),
        },
        "MLP neurons kept (image/text)": {
            "image": retained_neurons["image"],
            "text": retained_neurons["text"],
        },
        "MLP neurons removed": {
            "image": original_neurons["image"] - retained_neurons["image"],
            "text": original_neurons["text"] - retained_neurons["text"],
        },
        "Pruning ratio (image)": (
            100.0 * (original_neurons["image"] - retained_neurons["image"])
            / original_neurons["image"]
        ),
        "Pruning ratio (text)": (
            100.0 * (original_neurons["text"] - retained_neurons["text"])
            / original_neurons["text"]
        ),
        "Pruning method": labels["pruning_method"],
        "Image latency median/batch (ms)": image_latency,
        "Timed trials sum (ms)": trials_sum,
        "CUDA peak allocated (MB)": peak_mb,
        "Dataset": "CINIC-10",
        "Calibration subset ID": labels["calibration_subset_id"],
        "Optimization subset ID": labels.get("optimization_subset_id"),
        "Evaluation subset ID": labels["evaluation_subset_id"],
        "Runtime": {
            "Python": sys.version.split()[0],
            "PyTorch": str(torch.__version__),
            "CUDA": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "input": input_shape,
            "batch": input_shape[0],
            "warm-up": config["warmup"],
            "trials": config["trials"],
            "aggregation": "median",
        },
    }


def _completed_stage(stage_model_path, stage_metadata_path, expected, device):
    if not stage_model_path.is_file() or not stage_metadata_path.is_file():
        if stage_model_path.exists() or stage_metadata_path.exists():
            raise RuntimeError(f"Incomplete stage cache: {stage_model_path.parent}")
        return None
    metadata = json.loads(stage_metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        return None
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Stage cache mismatch for {key} at {stage_metadata_path}")
    model_sha = _file_hash(stage_model_path)
    if metadata.get("model_sha256") != model_sha:
        raise ValueError(f"Stage model checksum mismatch at {stage_model_path}")
    payload = _load_payload(stage_model_path, device)
    model = payload.get("model")
    if not isinstance(model, torch.nn.Module):
        raise ValueError(f"Invalid stage model object at {stage_model_path}")
    return model.to(device).eval(), payload["rng_state"], model_sha


def _save_completed_stage(stage_model_path, stage_metadata_path, model, metadata):
    rng_state = _rng_state()
    model_sha = _save_payload(stage_model_path, {
        "model": model,
        "rng_state": rng_state,
    })
    _atomic_json(stage_metadata_path, {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "model_sha256": model_sha,
        "activation_scale_projection": getattr(model, "activation_scale_projection", None),
    })
    return model_sha, rng_state


def _shared_quantization_cache(cache_root, config, quant_method, common_manifest, code_fingerprint):
    relevant_config = {
        key: config[key]
        for key in (
            "model_name", "seed", "weight_bits", "activation_bits",
            "quant_iterations", "method_batch_size",
        )
    }
    if quant_method == "FIMA-Q":
        relevant_config["fima_rank"] = config["fima_rank"]
    descriptor = {
        "quantization_method": quant_method,
        "quantization_options": config["quantization_options"][quant_method],
        "configuration": relevant_config,
        "common_manifest": common_manifest,
        "code_fingerprint": code_fingerprint,
        "seed": config["seed"],
    }
    fingerprint = _json_hash(descriptor)
    shared_id = f"{quant_method.lower().replace('-', '')}-{fingerprint[:16]}"
    relative_path = f"quantized/{shared_id}/stage_1.pt"
    directory = Path(cache_root) / "quantized" / shared_id
    expected = {
        "schema_version": SCHEMA_VERSION,
        "shared_quantization_fingerprint": fingerprint,
        "shared_quantization_id": shared_id,
        "model_name": config["model_name"],
        "base_weights_fingerprint": common_manifest["base_weights_fingerprint"],
        "code_fingerprint": code_fingerprint,
        "seed": config["seed"],
        "stage_number": 1,
        "stage_kind": "quantization",
        "method": quant_method,
        "options": config["quantization_options"][quant_method],
        "configuration": relevant_config,
        "input_model_sha256": common_manifest["base_weights_fingerprint"],
        "calibration_subset_id": common_manifest["calibration_subset_id"],
        "optimization_subset_id": common_manifest["optimization_subset_id"],
        "evaluation_subset_id": common_manifest["evaluation_subset_id"],
        "class_tokens_sha256": common_manifest["class_tokens_sha256"],
    }
    return {
        "id": shared_id,
        "path": relative_path,
        "directory": directory,
        "model_path": directory / "stage_1.pt",
        "metadata_path": directory / "stage_1.json",
        "expected": expected,
    }


def _save_main_quant_artifact(
    cache_root, shared, model, quant_method, config, common_manifest, *, copy_model=True,
):
    directory = Path(cache_root) / "main_quant" / (
        f"{quant_method}-{shared['id']}" + ("" if copy_model else "-reference")
    )
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.pt" if copy_model else shared["model_path"]
    state_dict_path = directory / "state_dict.pt"
    metadata_path = directory / "metadata.json"
    shared_sha = shared["sha256"]
    if _file_hash(shared["model_path"]) != shared_sha:
        raise ValueError("Shared quantization model checksum changed before main-quant export")

    if copy_model and model_path.exists():
        if _file_hash(model_path) != shared_sha:
            raise ValueError(f"Existing main-quant model differs from shared stage: {model_path}")
    elif copy_model:
        temporary = model_path.with_name(model_path.name + ".tmp")
        shutil.copyfile(shared["model_path"], temporary)
        os.replace(temporary, model_path)
    model_file_sha = _file_hash(model_path)
    if model_file_sha != shared_sha:
        raise ValueError("Main-quant model checksum does not match the shared stage")

    if not state_dict_path.is_file():
        _save_payload(state_dict_path, model.state_dict())
    state_dict_sha = _file_hash(state_dict_path)
    artifact_configuration = {
        key: config[key]
        for key in (
            "model_name", "seed", "weight_bits", "activation_bits",
            "quant_iterations", "method_batch_size",
        )
    }
    if quant_method == "FIMA-Q":
        artifact_configuration["fima_rank"] = config["fima_rank"]
    artifact_configuration["quantization_options"] = config["quantization_options"][quant_method]
    metadata = {
        "status": "complete",
        "method": quant_method,
        "weight_bits": config["weight_bits"],
        "activation_bits": config["activation_bits"],
        "shared_quantization_stage_id": shared["id"],
        "shared_quantization_stage_path": shared["path"],
        "shared_quantization_stage_sha256": shared_sha,
        "model_file": model_path.name if copy_model else shared["path"],
        "model_file_sha256": model_file_sha,
        "model_file_format": "shared stage payload containing model and RNG state",
        "state_dict_file": state_dict_path.name,
        "state_dict_sha256": state_dict_sha,
        "calibration_subset_id": common_manifest["calibration_subset_id"],
        "optimization_subset_id": common_manifest["optimization_subset_id"],
        "evaluation_subset_id": common_manifest["evaluation_subset_id"],
        "configuration": artifact_configuration,
        "activation_scale_projection": getattr(model, "activation_scale_projection", None),
    }
    if not copy_model:
        metadata["model_file_root"] = "cache root"
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, value in metadata.items():
            if existing.get(key) != value:
                raise ValueError(f"Existing main-quant metadata mismatch for {key}: {metadata_path}")
    else:
        _atomic_json(metadata_path, metadata)
    return {
        "method": quant_method,
        "path": str(directory.relative_to(cache_root)),
        "model_file": str(model_path.relative_to(cache_root)),
        "model_sha256": shared_sha,
        "state_dict_file": str(state_dict_path.relative_to(cache_root)),
        "state_dict_sha256": state_dict_sha,
        "metadata_file": str(metadata_path.relative_to(cache_root)),
    }


def _save_pruned_weight_artifact(cache_root, directory, model, model_sha, descriptor):
    model_path = directory / "stage_2.pt"
    if _file_hash(model_path) != model_sha:
        raise ValueError(f"Pruned stage checksum changed before export: {model_path}")
    state_path = directory / "state_dict.pt"
    metadata_path = directory / "weights_metadata.json"
    if not state_path.exists():
        _save_payload(state_path, model.state_dict())
    state_sha = _file_hash(state_path)
    metadata = {
        "status": "complete",
        "order": "quant_then_pruning",
        "pruning_method": descriptor["pruning_method"],
        "quantization_method": descriptor["quantization_method"],
        "model_file": str(model_path.relative_to(cache_root)),
        "model_sha256": model_sha,
        "state_dict_file": str(state_path.relative_to(cache_root)),
        "state_dict_sha256": state_sha,
        "model_file_format": "stage payload containing model and RNG state",
    }
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise ValueError(f"Existing pruned-weight metadata mismatch: {metadata_path}")
    else:
        _atomic_json(metadata_path, metadata)
    return {
        **metadata,
        "metadata_file": str(metadata_path.relative_to(cache_root)),
    }


def _pruning_only_result(model, model_sha, baseline, loader, tokens, device, config, directory,
                         labels, common_manifest, code_fingerprint, experiment_id, pruning_method):
    text_verification = None
    if config["pruning_options"].get(pruning_method, {}).get("prune_text") is False:
        text_verification = _verify_fp32_text_preserved(model, baseline)
    result_path = directory / "stage_1_result.json"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "stage_1_model_sha256": model_sha,
        "code_fingerprint": code_fingerprint,
        "evaluation_subset_id": common_manifest["evaluation_subset_id"],
        "class_tokens_sha256": common_manifest["class_tokens_sha256"],
    }
    if result_path.is_file():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("status") == "complete" and all(
            cached.get(key) == value for key, value in identity.items()
        ):
            print(f"Reusing pruning-only (stage_1) result: {result_path}")
            return cached
    stage_labels = {
        **labels,
        "label": f"pruning_then_quant / {pruning_method} (pruning only, stage_1)",
        "image_weight_setting": "original precision; pruned MLP (not quantized)",
        "text_weight_setting": "original precision; pruned MLP (not quantized)",
        "quantization_module_scope": {"image": (), "text": ()},
        "activation_setting": "not quantized",
        "final_fake_quant_grid_status": "not quantized (pruning-only stage_1)",
    }
    pruning_options = config["pruning_options"].get(pruning_method, {})
    for encoder in ("image", "text"):
        if pruning_options.get(f"prune_{encoder}") is False:
            stage_labels[f"{encoder}_weight_setting"] = "FP32; unpruned (not quantized)"
    # Evaluation draws DataLoader seeds from the global RNG; restore so stage_2 is unchanged.
    rng_state = _rng_state()
    try:
        result = _metrics(
            model, baseline, loader, tokens, device, config, directory, stage_labels,
        )
    finally:
        _restore_rng_state(rng_state)
    result.update(identity)
    result["Run quantization precision"] = {"weight_bits": None, "activation_bits": None}
    result["Stage precision"] = f"not quantized ({str(model.dtype).replace('torch.', '')})"
    result["stage"] = "stage_1 (pruning only)"
    result["experiment_id"] = experiment_id
    result["pruning_method"] = pruning_method
    result["quantization_method"] = None
    result["order"] = "pruning_then_quant"
    if text_verification is not None:
        result["Text FP32 verification"] = text_verification
    _atomic_json(result_path, result)
    print(f"Pruning-only (stage_1) Top-1: {result['Top-1 accuracy (%)']:.3f}% | {result_path}")
    return result


def _experiment(model, baseline, order, pruning_method, quant_method, images, optimization_images, tokens,
                loader, device, config, cache_root, common_manifest, code_fingerprint,
                main_quant_method=None, save_pruned_weights=False, copy_main_quant_model=True,
                evaluate_pruning_only=True):
    quant_only = pruning_method is None
    if quant_only and order != "quant_then_pruning":
        raise ValueError("quant-only evaluation requires quant_then_pruning")
    shared_quantization = (
        _shared_quantization_cache(
            cache_root, config, quant_method, common_manifest, code_fingerprint
        )
        if order == "quant_then_pruning" else None
    )
    descriptor = {
        "order": "quant_only" if quant_only else order,
        "pruning_method": pruning_method,
        "quantization_method": quant_method,
        "configuration": config,
        "common_manifest": common_manifest,
        "code_fingerprint": code_fingerprint,
    }
    if shared_quantization is not None:
        descriptor["shared_quantization_stage_id"] = shared_quantization["id"]
        descriptor["shared_quantization_stage_path"] = shared_quantization["path"]
    experiment_id = (
        f"{'quant_only' if quant_only else order}-{(pruning_method or 'none').lower()}-{quant_method.lower().replace('-', '')}-"
        f"{_json_hash(descriptor)[:12]}"
    )
    directory = Path(cache_root) / "experiments" / experiment_id
    directory.mkdir(parents=True, exist_ok=True)
    experiment_fingerprint = _json_hash(descriptor)
    method_order = (("quantization", quant_method),) if quant_only else (
        (("pruning", pruning_method), ("quantization", quant_method))
        if order == "pruning_then_quant"
        else (("quantization", quant_method), ("pruning", pruning_method))
    )
    previous_sha = common_manifest["base_weights_fingerprint"]
    current_model = None
    stage_1_rng = None
    pruning_only_result = None
    shared_quantization_sha = None
    main_quant_artifact = None
    quantization_options = config["quantization_options"][quant_method]
    encoder_scope = {
        key: quantization_options[key] for key in ("quantize_image", "quantize_text")
    }
    quantization_scopes = _quantization_scopes(quant_method, **encoder_scope)
    preserve_text = (
        pruning_method == "CORP"
        and not config["pruning_options"]["CORP"]["prune_text"]
        and not encoder_scope["quantize_text"]
    )

    def verify_stage(value, quantized):
        if quantized:
            verify_clip_activation_quantization(value, config["activation_bits"], **encoder_scope)
            verify_clip_weight_quantization(value, config["weight_bits"], **encoder_scope)
        if preserve_text:
            _verify_fp32_text_preserved(value, baseline)
        if pruning_method == "CORP" and order == "pruning_then_quant":
            _verify_corp_mlp_selection(value, baseline, config)
    setting_scope = "patch, attention, MLP and projection weights"
    labels = {
        "label": f"quant_only / {quant_method}" if quant_only else f"{order} / {pruning_method} + {quant_method}",
        "pruning_method": pruning_method or "none",
        "image_weight_setting": (
            f"W{config['weight_bits']} fake on {setting_scope}; FP32 parameter storage"
        ),
        "text_weight_setting": (
            f"W{config['weight_bits']} fake on {setting_scope}; FP32 parameter storage"
        ),
        "quantization_module_scope": quantization_scopes,
        "activation_setting": (
            f"A{config['activation_bits']} fake; patch input A8; FP arithmetic"
        ),
        "final_fake_quant_grid_status": (
            "verified on quantization grids" if quant_only else
            _final_quantization_grid_status(order, pruning_method, config["pruning_ratio"])
        ),
        "calibration_subset_id": common_manifest["calibration_subset_id"],
        "optimization_subset_id": common_manifest["optimization_subset_id"],
        "evaluation_subset_id": common_manifest["evaluation_subset_id"],
        "class_tokens_sha256": common_manifest["class_tokens_sha256"],
    }
    if not all(encoder_scope.values()):
        labels["quantization_encoder_scope"] = encoder_scope
        for encoder in ("image", "text"):
            if not encoder_scope[f"quantize_{encoder}"]:
                labels[f"{encoder}_weight_setting"] = "FP32; not quantized"
        labels["activation_setting"] = (
            f"image A{config['activation_bits']} fake; patch input A8; text FP32; FP arithmetic"
            if encoder_scope["quantize_image"]
            else f"image FP32; text A{config['activation_bits']} fake; FP arithmetic"
        )

    for stage_number, (kind, method) in enumerate(method_order, start=1):
        if (evaluate_pruning_only and not quant_only and order == "pruning_then_quant"
                and stage_number == 2 and current_model is not None):
            pruning_only_result = _pruning_only_result(
                current_model, previous_sha, baseline, loader, tokens, device, config, directory,
                labels, common_manifest, code_fingerprint, experiment_id, pruning_method,
            )
        uses_shared_quantization = (
            shared_quantization is not None and kind == "quantization"
        )
        if uses_shared_quantization:
            shared_quantization["directory"].mkdir(parents=True, exist_ok=True)
            stage_model_path = shared_quantization["model_path"]
            stage_metadata_path = shared_quantization["metadata_path"]
        else:
            stage_model_path = directory / f"stage_{stage_number}.pt"
            stage_metadata_path = directory / f"stage_{stage_number}.json"
        options = (
            config["pruning_options"][method]
            if kind == "pruning"
            else config["quantization_options"][method]
        )
        if uses_shared_quantization:
            expected = shared_quantization["expected"]
        else:
            expected = {
                "schema_version": SCHEMA_VERSION,
                "experiment_fingerprint": experiment_fingerprint,
                "model_name": config["model_name"],
                "base_weights_fingerprint": common_manifest["base_weights_fingerprint"],
                "code_fingerprint": code_fingerprint,
                "seed": config["seed"],
                "stage_number": stage_number,
                "stage_kind": kind,
                "method": method,
                "options": options,
                "input_model_sha256": previous_sha,
                "calibration_subset_id": common_manifest["calibration_subset_id"],
                "optimization_subset_id": common_manifest["optimization_subset_id"],
                "evaluation_subset_id": common_manifest["evaluation_subset_id"],
                "class_tokens_sha256": common_manifest["class_tokens_sha256"],
            }
            if shared_quantization is not None and kind == "pruning":
                expected["shared_quantization_stage_id"] = shared_quantization["id"]
                expected["shared_quantization_stage_path"] = shared_quantization["path"]
                expected["shared_quantization_stage_sha256"] = previous_sha
        cached = _completed_stage(
            stage_model_path, stage_metadata_path, expected, device
        )
        if cached is not None:
            current_model, restored_rng, previous_sha = cached
            verify_stage(
                current_model, kind == "quantization" or (order == "quant_then_pruning" and stage_number == 2)
            )
            _restore_rng_state(restored_rng)
            if stage_number == 1:
                stage_1_rng = restored_rng
            if uses_shared_quantization:
                shared_quantization_sha = previous_sha
                if main_quant_method == quant_method:
                    main_quant_artifact = _save_main_quant_artifact(
                        cache_root,
                        {
                            **shared_quantization,
                            "sha256": shared_quantization_sha,
                        },
                        current_model,
                        quant_method,
                        config,
                        common_manifest,
                        copy_model=copy_main_quant_model,
                    )
            continue

        if stage_number == 1:
            _seed_everything(config["seed"])
            stage_input = model
        else:
            if current_model is None:
                current_model, restored_rng, previous_sha = _completed_stage(
                    directory / "stage_1.pt",
                    directory / "stage_1.json",
                    {
                        "schema_version": SCHEMA_VERSION,
                        "experiment_fingerprint": experiment_fingerprint,
                        "model_name": config["model_name"],
                        "base_weights_fingerprint": common_manifest["base_weights_fingerprint"],
                        "code_fingerprint": code_fingerprint,
                        "seed": config["seed"],
                        "stage_number": 1,
                        "stage_kind": method_order[0][0],
                        "method": method_order[0][1],
                        "options": (
                            config["pruning_options"][method_order[0][1]]
                            if method_order[0][0] == "pruning"
                            else config["quantization_options"][method_order[0][1]]
                        ),
                        "input_model_sha256": common_manifest["base_weights_fingerprint"],
                        "calibration_subset_id": common_manifest["calibration_subset_id"],
                        "optimization_subset_id": common_manifest["optimization_subset_id"],
                        "evaluation_subset_id": common_manifest["evaluation_subset_id"],
                        "class_tokens_sha256": common_manifest["class_tokens_sha256"],
                    },
                    device,
                )
                if current_model is None:
                    raise RuntimeError(f"Stage 1 cache is missing for {experiment_id}")
                verify_stage(current_model, method_order[0][0] == "quantization")
                _restore_rng_state(restored_rng)
                stage_1_rng = restored_rng
            else:
                _restore_rng_state(stage_1_rng)
            stage_input = current_model

        try:
            if kind == "pruning":
                output_model = _run_pruner(method, stage_input, images, tokens, config)
                if order == "quant_then_pruning":
                    if method == "CORP" and config["pruning_ratio"] > 0:
                        requantize_corp_projection_weights(output_model, config["weight_bits"])
                    recalibrate_clip_activations(
                        output_model, images, tokens, config["weight_bits"],
                        config["activation_bits"], token_wise=quant_method != "APHQ-ViT",
                    )
            else:
                output_model = _run_quantizer(
                    method, stage_input, images, optimization_images, tokens, config
                )
            verify_stage(
                output_model, kind == "quantization" or (order == "quant_then_pruning" and stage_number == 2)
            )
        except (RuntimeError, ValueError) as error:
            failure = {
                **descriptor,
                "status": "failed",
                "failed_stage": stage_number,
                "failed_method": method,
                "error_type": type(error).__name__,
                "error": str(error),
                "completed_stage_1": stage_1_rng is not None,
            }
            if shared_quantization is not None:
                failure["shared_quantization_stage"] = {
                    "id": shared_quantization["id"],
                    "path": shared_quantization["path"],
                    "sha256": shared_quantization_sha,
                }
            if main_quant_artifact is not None:
                failure["main_quant_artifact"] = main_quant_artifact
            if pruning_only_result is not None:
                failure["pruning_only"] = pruning_only_result
            _atomic_json(directory / "experiment_result.json", failure)
            print(f"FAILED {labels['label']} at {kind}/{method}: {type(error).__name__}: {error}")
            if isinstance(error, ReconstructionNonFiniteError):
                raise
            return failure

        output_model.eval()
        previous_sha, saved_rng = _save_completed_stage(
            stage_model_path, stage_metadata_path, output_model, expected
        )
        del output_model
        loaded = _completed_stage(stage_model_path, stage_metadata_path, expected, device)
        if loaded is None:
            raise RuntimeError(f"Saved stage could not be reloaded for {experiment_id}")
        current_model, _, loaded_sha = loaded
        if loaded_sha != previous_sha:
            raise RuntimeError(f"Saved stage checksum changed for {experiment_id}")
        verify_stage(
            current_model, kind == "quantization" or (order == "quant_then_pruning" and stage_number == 2)
        )
        if stage_number == 2:
            del stage_input
        if stage_number == 1:
            stage_1_rng = saved_rng
        if uses_shared_quantization:
            shared_quantization_sha = previous_sha
            if main_quant_method == quant_method:
                main_quant_artifact = _save_main_quant_artifact(
                    cache_root,
                    {
                        **shared_quantization,
                        "sha256": shared_quantization_sha,
                    },
                    current_model,
                    quant_method,
                    config,
                    common_manifest,
                    copy_model=copy_main_quant_model,
                )

    result = _metrics(
        current_model,
        baseline,
        loader,
        tokens,
        device,
        config,
        directory,
        labels,
    )
    result["experiment_id"] = experiment_id
    result["quantization_method"] = quant_method
    result["pruning_method"] = pruning_method
    result["order"] = "quant_only" if quant_only else order
    if shared_quantization is not None:
        result["shared_quantization_stage"] = {
            "id": shared_quantization["id"],
            "path": shared_quantization["path"],
            "sha256": shared_quantization_sha,
        }
    if main_quant_artifact is not None:
        result["main_quant_artifact"] = main_quant_artifact
    if pruning_only_result is not None:
        result["pruning_only"] = pruning_only_result
    if save_pruned_weights and not quant_only and order == "quant_then_pruning":
        result["pruned_weight_artifact"] = _save_pruned_weight_artifact(
            cache_root, directory, current_model, previous_sha, descriptor
        )
    result["Weight grid verification"] = verify_clip_weight_quantization(
        current_model, config["weight_bits"], **encoder_scope
    )
    result["Activation quantizer verification"] = verify_clip_activation_quantization(
        current_model, config["activation_bits"], **encoder_scope
    )
    if preserve_text:
        result["Text FP32 verification"] = _verify_fp32_text_preserved(current_model, baseline)
    result["activation_scale_projection"] = getattr(current_model, "activation_scale_projection", None)
    result["Post-pruning quantization"] = (
        "CORP compensation, saved-grid weight requantization, then valid-set activation recalibration"
        if not quant_only and order == "quant_then_pruning" and pruning_method == "CORP" and config["pruning_ratio"] > 0
        else "valid-set activation recalibration after pruning"
        if not quant_only and order == "quant_then_pruning" else "not applicable"
    )
    result["resume_support"] = "completed-stage checkpoints only; optimizer-step resume is unavailable in method APIs"
    _atomic_json(directory / "experiment_result.json", {
        **descriptor,
        **result,
    })
    return result


def run_ordered_experiments(
    *,
    order,
    project_root,
    data_root,
    selected_combinations=None,
    cache_root="caching/runs",
    calibration_per_class=None,
    evaluation_per_class=9000,
    calibration_batch_size=16,
    evaluation_batch_size=64,
    method_batch_size=16,
    workers=2,
    seed=42,
    pruning_ratio=0.25,
    weight_bits=3,
    activation_bits=3,
    main_quant_method=None,
    quant_iterations=20000,
    snapvit_evolution_steps=8,
    snapvit_population_size=8,
    corp_lambda_reg=1e-3,
    fima_rank=5,
    warmup=5,
    trials=20,
    run_baseline_rtn=True,
    quant_only_method=None,
    evaluate_quant_only=False,
    save_pruned_weights=False,
    copy_main_quant_model=True,
    stop_on_quant_failure=False,
    evaluate_pruning_only=True,
    corp_prune_image=True,
    corp_prune_text=True,
    ls_vit_quantize_image=True,
    ls_vit_quantize_text=True,
):
    if order not in ("pruning_then_quant", "quant_then_pruning"):
        raise ValueError(f"Unsupported compression order: {order}")
    quantization_methods = {"APHQ-ViT", "FIMA-Q", "LS-ViT"}
    for name, value in (
        ("run_baseline_rtn", run_baseline_rtn),
        ("evaluate_quant_only", evaluate_quant_only),
        ("save_pruned_weights", save_pruned_weights),
        ("copy_main_quant_model", copy_main_quant_model),
        ("stop_on_quant_failure", stop_on_quant_failure),
        ("evaluate_pruning_only", evaluate_pruning_only),
        ("corp_prune_image", corp_prune_image),
        ("corp_prune_text", corp_prune_text),
        ("ls_vit_quantize_image", ls_vit_quantize_image),
        ("ls_vit_quantize_text", ls_vit_quantize_text),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a bool")
    if not (corp_prune_image or corp_prune_text):
        raise ValueError("At least one CORP encoder must be selected")
    if not (ls_vit_quantize_image or ls_vit_quantize_text):
        raise ValueError("At least one LS-ViT encoder must be selected")
    if not all((corp_prune_image, corp_prune_text, ls_vit_quantize_image, ls_vit_quantize_text)):
        if (order != "pruning_then_quant" or quant_only_method is not None
                or main_quant_method is not None):
            raise ValueError("Partial encoder selection requires CORP then LS-ViT")
    if quant_only_method is not None:
        if not isinstance(quant_only_method, str) or quant_only_method not in quantization_methods:
            raise ValueError("quant_only_method must be None, APHQ-ViT, FIMA-Q, or LS-ViT")
        if order != "quant_then_pruning":
            raise ValueError("quant_only_method requires quant_then_pruning")
    if evaluate_quant_only and quant_only_method is None:
        raise ValueError("evaluate_quant_only requires quant_only_method")
    if main_quant_method is not None:
        if not isinstance(main_quant_method, str) or main_quant_method not in quantization_methods:
            raise ValueError(
                "main_quant_method must be None, APHQ-ViT, FIMA-Q, or LS-ViT"
            )
        if order != "quant_then_pruning":
            raise ValueError("main_quant_method is supported only for quant_then_pruning")
    if selected_combinations is None:
        selected_combinations = () if quant_only_method is not None else COMBINATIONS
    else:
        try:
            selected_combinations = tuple(selected_combinations)
        except TypeError as error:
            raise ValueError("selected_combinations must be a non-empty sequence of method pairs") from error
        if (not selected_combinations and quant_only_method is None) or any(
            not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(not isinstance(name, str) for name in pair)
            for pair in selected_combinations
        ):
            raise ValueError("selected_combinations must contain method pairs")
        selected_combinations = tuple(tuple(pair) for pair in selected_combinations)
        if len(set(selected_combinations)) != len(selected_combinations):
            raise ValueError("selected_combinations must not contain duplicates")
        unsupported = set(selected_combinations) - set(COMBINATIONS)
        if unsupported:
            raise ValueError(f"Unsupported method combinations: {sorted(unsupported)}")
        if order == "pruning_then_quant" and ("APoZ", "APHQ-ViT") in selected_combinations:
            raise ValueError("APoZ then APHQ-ViT is unsupported because QuickGELU APoZ scores are tied")
    if main_quant_method is not None and not any(
        quant_method == main_quant_method
        for _, quant_method in selected_combinations
    ) and quant_only_method != main_quant_method:
        raise ValueError("main_quant_method must be included in selected_combinations")
    if not all((corp_prune_image, corp_prune_text, ls_vit_quantize_image, ls_vit_quantize_text)):
        if selected_combinations != (("CORP", "LS-ViT"),):
            raise ValueError("Partial encoder selection supports only the CORP then LS-ViT pair")
    project_root = Path(project_root).expanduser().resolve()
    cache_root = Path(cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    required = (
        project_root / "clip" / "model.py",
        project_root / "pruning" / "apoz.py",
        project_root / "quant" / "aphq_vit.py",
    )
    if any(not path.is_file() for path in required):
        raise FileNotFoundError(f"Project root does not contain required CLIP/method files: {project_root}")
    positive_integers = {
        "evaluation_per_class": evaluation_per_class,
        "calibration_batch_size": calibration_batch_size,
        "evaluation_batch_size": evaluation_batch_size,
        "method_batch_size": method_batch_size,
        "quant_iterations": quant_iterations,
        "snapvit_evolution_steps": snapvit_evolution_steps,
        "fima_rank": fima_rank,
        "trials": trials,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in positive_integers.values()
    ):
        raise ValueError(f"Positive integer settings required: {positive_integers}")
    if calibration_per_class is not None:
        raise ValueError("calibration_per_class is obsolete; calibration uses 128 total valid samples")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be a non-negative integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if (
        isinstance(pruning_ratio, bool)
        or not isinstance(pruning_ratio, (int, float))
        or not 0 <= pruning_ratio < 1
    ):
        raise ValueError("pruning_ratio must be in [0, 1)")
    if isinstance(weight_bits, bool) or not isinstance(weight_bits, int) or not 2 <= weight_bits <= 8:
        raise ValueError("weight_bits must be an integer from 2 through 8 for all three quantizers")
    if isinstance(activation_bits, bool) or not isinstance(activation_bits, int) or not 2 <= activation_bits <= 16:
        raise ValueError("activation_bits must be an integer from 2 through 16")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(snapvit_population_size, bool)
        or not isinstance(snapvit_population_size, int)
        or snapvit_population_size < 2
    ):
        raise ValueError("snapvit_population_size must be an integer of at least two")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_fingerprint = {
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    config = {
        "model_name": "ViT-B/32",
        "calibration_samples": 128,
        "optimization_samples": 1024,
        "evaluation_per_class": evaluation_per_class,
        "calibration_batch_size": calibration_batch_size,
        "evaluation_batch_size": evaluation_batch_size,
        "method_batch_size": method_batch_size,
        "workers": workers,
        "seed": seed,
        "pruning_ratio": pruning_ratio,
        "weight_bits": weight_bits,
        "activation_bits": activation_bits,
        "main_quant_method": main_quant_method,
        "run_baseline_rtn": run_baseline_rtn,
        "quant_only_method": quant_only_method,
        "evaluate_quant_only": evaluate_quant_only,
        "save_pruned_weights": save_pruned_weights,
        "copy_main_quant_model": copy_main_quant_model,
        "stop_on_quant_failure": stop_on_quant_failure,
        "quant_iterations": quant_iterations,
        "selected_combinations": [list(pair) for pair in selected_combinations],
        "snapvit_evolution_steps": snapvit_evolution_steps,
        "snapvit_population_size": snapvit_population_size,
        "corp_lambda_reg": corp_lambda_reg,
        "fima_rank": fima_rank,
        "warmup": warmup,
        "trials": trials,
        "pruning_options": {
            name: {
                "pruning_ratio": pruning_ratio,
                "prune_image": corp_prune_image if name == "CORP" else True,
                "prune_text": corp_prune_text if name == "CORP" else True,
                "method_batch_size": method_batch_size,
                "evolution_steps": snapvit_evolution_steps if name == "SnapViT" else None,
                "population_size": snapvit_population_size if name == "SnapViT" else None,
                "lambda_reg": corp_lambda_reg if name == "CORP" else None,
            }
            for name in ("SnapViT", "CORP")
        },
        "quantization_options": {
            name: {
                "weight_bits": weight_bits,
                "activation_bits": activation_bits,
                "quantize_image": ls_vit_quantize_image if name == "LS-ViT" else True,
                "quantize_text": ls_vit_quantize_text if name == "LS-ViT" else True,
                "iterations": quant_iterations,
                "method_batch_size": method_batch_size,
                "fima_rank": fima_rank if name == "FIMA-Q" else None,
            }
            for name in ("APHQ-ViT", "FIMA-Q", "LS-ViT")
        },
    }
    code_fingerprint = _source_fingerprint(project_root)
    baseline, weights_fingerprint, preprocess = _load_or_create_base(
        cache_root, config["model_name"], device, code_fingerprint, runtime_fingerprint
    )
    config["runtime_fingerprint"] = runtime_fingerprint
    calibration_images, optimization_images, tokens, evaluation_loader, subset_manifest = _prepare_official_dataset(
        data_root, preprocess, seed, config
    )
    common_manifest = {
        "model_name": config["model_name"],
        "runtime_fingerprint": runtime_fingerprint,
        "base_weights_fingerprint": weights_fingerprint,
        "code_fingerprint": code_fingerprint,
        "calibration_subset_id": subset_manifest["calibration_id"],
        "optimization_subset_id": subset_manifest["optimization_id"],
        "evaluation_subset_id": subset_manifest["evaluation_id"],
        "class_tokens_sha256": subset_manifest["class_tokens_sha256"],
        "subset_manifest": subset_manifest,
        "seed": seed,
        "preprocess": str(preprocess),
        "class_names": list(CIFAR10_CLASSES),
    }
    dataset_manifest_path = (
        cache_root
        / "datasets"
        / f"cinic10-{subset_manifest['calibration_id'][:12]}-{subset_manifest['optimization_id'][:12]}-{subset_manifest['evaluation_id'][:12]}.json"
    )
    _atomic_json(dataset_manifest_path, common_manifest)
    print(
        "Dataset=CINIC-10 | calibration=valid 128 total | optimization=valid 1024 total | "
        f"evaluation=test {evaluation_per_class}/class "
        f"({evaluation_per_class * len(CIFAR10_CLASSES)} total) | seed={seed}"
    )
    print(f"Device={device} | model={config['model_name']} | order={order}")

    baseline_labels = {
        "label": "Original",
        "pruning_method": "none",
        "image_weight_setting": "original precision",
        "text_weight_setting": "original precision",
        "quantization_module_scope": {"image": (), "text": ()},
        "final_fake_quant_grid_status": "not quantized",
        "calibration_subset_id": subset_manifest["calibration_id"],
        "optimization_subset_id": subset_manifest["optimization_id"],
        "evaluation_subset_id": subset_manifest["evaluation_id"],
    }
    results = []
    if run_baseline_rtn:
        baseline_result = _metrics(
            baseline, baseline, evaluation_loader, tokens, device, config, cache_root,
            baseline_labels,
        )
        results.append(baseline_result)
        rtn = quantize_rtn(
            baseline, weight_bits=weight_bits, activation_bits=activation_bits,
            calibration_images=calibration_images, calibration_tokens=tokens,
        ).eval()
        rtn_labels = {
            **baseline_labels,
            "label": "RTN",
            "image_weight_setting": f"W{weight_bits} per-channel RTN fake; FP32 parameter storage",
            "text_weight_setting": f"W{weight_bits} per-channel RTN fake; FP32 parameter storage",
            "activation_setting": f"A{activation_bits} min-max fake; patch input A8; FP arithmetic",
            "quantization_module_scope": _quantization_scopes("FIMA-Q"),
            "final_fake_quant_grid_status": "verified on saved RTN grids",
        }
        rtn_result = _metrics(
            rtn, baseline, evaluation_loader, tokens, device, config, cache_root, rtn_labels,
        )
        rtn_result["Weight grid verification"] = verify_clip_weight_quantization(rtn, weight_bits)
        rtn_result["Activation quantizer verification"] = verify_clip_activation_quantization(rtn, activation_bits)
        results.append(rtn_result)
        del rtn
    else:
        print("Skipping Original and RTN evaluation; the original model remains the reference.")
    if quant_only_method is not None and (evaluate_quant_only or not selected_combinations):
        result = _experiment(
            baseline, baseline, order, None, quant_only_method, calibration_images,
            optimization_images, tokens, evaluation_loader, device, config, cache_root,
            common_manifest, code_fingerprint, main_quant_method,
            copy_main_quant_model=copy_main_quant_model,
        )
        results.append(result)
        if result.get("status") != "complete":
            raise RuntimeError(f"Quant-only evaluation failed; pruning will not retry quantization: {result}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for pruning_method, quant_method in selected_combinations:
        if order == "pruning_then_quant" and (pruning_method, quant_method) == ("APoZ", "APHQ-ViT"):
            continue
        result = _experiment(
            baseline,
            baseline,
            order,
            pruning_method,
            quant_method,
            calibration_images,
            optimization_images,
            tokens,
            evaluation_loader,
            device,
            config,
            cache_root,
            common_manifest,
            code_fingerprint,
            main_quant_method,
            save_pruned_weights=save_pruned_weights,
            copy_main_quant_model=copy_main_quant_model,
            evaluate_pruning_only=evaluate_pruning_only,
        )
        results.append(result)
        if (stop_on_quant_failure and result.get("status") == "failed"
                and result.get("failed_stage") == 1 and order == "quant_then_pruning"):
            raise RuntimeError(f"Shared quantization failed; remaining combinations will not retry it: {result}")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(json.dumps(results, indent=2, ensure_ascii=False))
    ranked = sorted(
        (item for item in results if item.get("status") == "complete"),
        key=lambda item: item["Top-1 accuracy (%)"],
        reverse=True,
    )
    print("\nAccuracy ranking (not a multi-objective winner):")
    for rank, item in enumerate(ranked, start=1):
        print(f"{rank:2d}. {item['label']}: {item['Top-1 accuracy (%)']:.3f}%")
    pruning_only_items = [
        item for item in results
        if isinstance(item.get("pruning_only"), dict) and item["pruning_only"].get("status") == "complete"
    ]
    if pruning_only_items:
        print("\nPruning-only (stage_1) vs final (stage_2) Top-1:")
        for item in pruning_only_items:
            final_accuracy = item.get("Top-1 accuracy (%)")
            final_text = f"{final_accuracy:.3f}%" if final_accuracy is not None else "failed"
            print(
                f"  {item['pruning_only']['label']}: {item['pruning_only']['Top-1 accuracy (%)']:.3f}% "
                f"-> {item.get('label', 'final stage_2')}: {final_text}"
            )
    summary_fingerprint = _json_hash({
        "config": config,
        "manifest": common_manifest,
    })
    summary_path = cache_root / f"comparison-{order}-{summary_fingerprint[:12]}.json"
    _atomic_json(summary_path, {
        "order": order,
        "configuration": config,
        "dataset_manifest_path": str(dataset_manifest_path),
        "dataset_manifest": common_manifest,
        "main_quant_artifact": next(
            (
                item["main_quant_artifact"]
                for item in results
                if item.get("main_quant_artifact") is not None
            ),
            None,
        ),
        "results": results,
    })
    print(f"Saved comparison summary: {summary_path}")
    return results


def _precision_title_suffix(results):
    precisions = set()
    unknown = False
    for item in results:
        precision = item.get("Run quantization precision")
        if not isinstance(precision, dict):
            unknown = True
            continue
        weight_bits = precision.get("weight_bits")
        activation_bits = precision.get("activation_bits")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (weight_bits, activation_bits)):
            unknown = True
            continue
        quantize_image = precision.get("quantize_image", True)
        quantize_text = precision.get("quantize_text", True)
        if not isinstance(quantize_image, bool) or not isinstance(quantize_text, bool):
            unknown = True
            continue
        precisions.add((weight_bits, activation_bits, quantize_image, quantize_text))
    if len(precisions) > 1:
        return "mixed precision"
    if unknown:
        return "mixed or unknown precision" if precisions else "precision unavailable"
    if not precisions:
        return "precision unavailable"
    weight_bits, activation_bits, quantize_image, quantize_text = next(iter(precisions))
    scope = ", image only" if quantize_image and not quantize_text else (
        ", text only" if quantize_text and not quantize_image else ""
    )
    return f"W{weight_bits}A{activation_bits}{scope}"


def plot_comparison(results, title):
    import matplotlib.pyplot as plt

    successful = [item for item in results if item.get("status") == "complete"]
    if not successful:
        raise ValueError("No completed results are available to plot")
    precision_suffix = _precision_title_suffix(successful)
    labels = [item["label"] for item in successful]
    figure, axes = plt.subplots(4, 4, figsize=(26, 22))

    def single(axis, key, title_text, divisor=1.0, nested=None):
        values = []
        for item in successful:
            value = item.get(key)
            if nested is not None:
                value = value[nested]
            values.append(value)
        if all(value is None for value in values):
            axis.set_title(title_text)
            axis.text(0.5, 0.5, "CUDA unavailable", ha="center", va="center")
            return
        plotted = [0.0 if value is None else float(value) / divisor for value in values]
        axis.bar(range(len(labels)), plotted)
        axis.set_title(title_text)
        axis.set_ylabel(title_text)
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
        axis.grid(axis="y", alpha=0.25)

    def grouped(axis, title_text, series, divisor=1.0):
        positions = torch.arange(len(labels), dtype=torch.float32).numpy()
        width = 0.8 / len(series)
        for index, (key, nested, series_name) in enumerate(series):
            values = [
                (item[key][nested] if nested is not None else item[key]) / divisor
                for item in successful
            ]
            axis.bar(
                positions - 0.4 + width * (index + 0.5),
                values,
                width,
                label=series_name,
            )
        axis.set_title(title_text)
        axis.set_ylabel(title_text)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.25)

    single(axes.flat[0], "Top-1 accuracy (%)", "Top-1 accuracy (%)")
    single(axes.flat[1], "state_dict file size (bytes)", "state_dict file size (MB)", 1024.0 ** 2)
    single(axes.flat[2], "File ratio original/model (x)", "File ratio original/model (x)")
    single(axes.flat[3], "Parameter count", "Parameter count (M)", 1_000_000.0)
    single(axes.flat[4], "Parameter bytes", "Parameter bytes (MB)", 1024.0 ** 2)
    single(axes.flat[5], "Target sparsity (zero/total)", "Target sparsity (%)", nested="percent")
    single(axes.flat[6], "All sparsity (zero/total)", "All sparsity (%)", nested="percent")
    grouped(
        axes.flat[7],
        "MLP neurons kept",
        (
            ("MLP neurons kept (image/text)", "image", "image"),
            ("MLP neurons kept (image/text)", "text", "text"),
        ),
        1_000.0,
    )
    grouped(
        axes.flat[8],
        "MLP neurons removed",
        (
            ("MLP neurons removed", "image", "image"),
            ("MLP neurons removed", "text", "text"),
        ),
        1_000.0,
    )
    grouped(
        axes.flat[9],
        "Pruning ratio (%)",
        (
            ("Pruning ratio (image)", None, "image"),
            ("Pruning ratio (text)", None, "text"),
        ),
    )
    single(
        axes.flat[10],
        "Image latency median/batch (ms)",
        "Image latency median/batch (ms)",
    )
    single(axes.flat[11], "Timed trials sum (ms)", "Timed trials sum (ms)")
    single(axes.flat[12], "CUDA peak allocated (MB)", "CUDA peak allocated (MB)")
    dtype_names = sorted({
        dtype
        for item in successful
        for dtype in item["Parameter dtype counts"]
    })
    positions = torch.arange(len(labels), dtype=torch.float32).numpy()
    width = 0.8 / len(dtype_names)
    for index, dtype in enumerate(dtype_names):
        values = [
            item["Parameter dtype counts"].get(dtype, 0) / 1_000_000.0
            for item in successful
        ]
        axes.flat[13].bar(
            positions - 0.4 + width * (index + 0.5),
            values,
            width,
            label=dtype,
        )
    axes.flat[13].set_title("Parameter count by dtype (M)")
    axes.flat[13].set_ylabel("Parameter count (M)")
    axes.flat[13].set_xticks(positions)
    axes.flat[13].set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    axes.flat[13].legend(fontsize=8)
    axes.flat[13].grid(axis="y", alpha=0.25)
    for axis in axes.flat[14:]:
        axis.set_visible(False)
    for axis in axes.flat:
        if axis.get_visible():
            axis.set_title(f"{axis.get_title()} ({precision_suffix})")
    figure.suptitle(f"{title} ({precision_suffix})")
    figure.tight_layout()
    plt.show()
