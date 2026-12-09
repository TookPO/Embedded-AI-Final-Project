"""Image-only LS-ViT bagging with shared weight grids and learned activation scales."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from quant.activation_quant import (
    AffineActivationQuantizer,
    WeightQuantizationGrid,
    prepare_clip_quantization,
    reconstruct_clip_projection,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)
from quant.ls_vit import _clip_blocks, _reconstruct_block


CINIC_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
IMAGENETTE_NAMES = {
    "n01440764": "tench", "n02102040": "English springer",
    "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn",
    "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888257": "parachute",
}


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def seed_training(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {
        "python": random.getstate(), "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA checkpoint cannot resume without CUDA")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def select_indices(dataset, count, seed, excluded=()):
    from caching.combination_runner import _class_balanced_total_indices

    size = len(dataset)
    excluded = set(excluded)
    if any(type(index) is not int or not 0 <= index < size for index in excluded):
        raise ValueError("Exclusion indices are outside the dataset")
    if type(count) is not int or count < 1:
        raise ValueError("Sample count must be positive")
    available = [index for index in range(size) if index not in excluded]
    if count > len(available):
        raise ValueError("Not enough disjoint calibration images")
    eligible = SimpleNamespace(
        root=dataset.root, classes=dataset.classes,
        samples=[dataset.samples[index] for index in available],
    )
    selected, _allocation = _class_balanced_total_indices(eligible, count, seed)
    return [available[index] for index in selected]


def sample_manifest(dataset, indices, seed, role):
    root = Path(dataset.root)
    return {
        "split": "CINIC-10/valid", "seed": seed, "role": role,
        "dataset_size": len(dataset), "classes": list(dataset.classes),
        "samples": [
            {"index": index,
             "path": Path(dataset.samples[index][0]).relative_to(root).as_posix(),
             "label": int(dataset.samples[index][1])}
            for index in indices
        ],
    }


def manifest_indices(dataset, manifest):
    indices = [sample["index"] for sample in manifest["samples"]]
    if any(type(index) is not int or not 0 <= index < len(dataset) for index in indices):
        raise ValueError("Manifest contains invalid dataset indices")
    expected = sample_manifest(dataset, indices, manifest["seed"], manifest["role"])
    if manifest != expected or len(indices) != len(set(indices)):
        raise ValueError("Calibration manifest does not match the dataset enumeration")
    return indices


def combine_rounding(records):
    if len(records) != 3:
        raise ValueError("Exactly three members are required")
    base = records[0]
    for record in records:
        for key in ("floor", "scale", "zero_point"):
            if not torch.equal(record[key], base[key]):
                raise ValueError(f"Different {key}: rounding votes require one common grid/floor")
        if record["levels"] != 7:
            raise ValueError("Expected affine W3 levels=7")
        if (not torch.isfinite(record["scale"]).all()
                or not (record["scale"] > 0).all()
                or not torch.isfinite(record["floor"]).all()
                or not torch.isfinite(record["zero_point"]).all()
                or not torch.equal(record["floor"], record["floor"].round())
                or not torch.equal(record["zero_point"], record["zero_point"].round())):
            raise ValueError("Invalid rounding floor or grid")
        hard = record["hard_u"]
        if hard.shape != base["floor"].shape or not ((hard == 0) | (hard == 1)).all():
            raise ValueError("Rounding decisions must be binary and match the weight shape")
    votes = torch.stack([record["hard_u"].bool() for record in records])
    hard = votes.sum(0) >= 2
    disagreement = (votes.any(0) != votes.all(0))
    changed = hard != votes[0]
    soft_mismatches = None
    if all("soft_h" in record for record in records):
        soft = torch.stack([record["soft_h"] for record in records])
        if (soft.shape != votes.shape or not torch.isfinite(soft).all()
                or not ((soft >= 0) & (soft <= 1)).all()):
            raise ValueError("Invalid soft rounding")
        soft_mismatches = int(((soft.mean(0) >= 0.5) != hard).sum())
    # Affine equivalent of clamp(floor(W/s) + u, qmin=-z, qmax=7-z).
    codes = (base["floor"] + hard + base["zero_point"]).clamp(0, 7)
    weight = (codes - base["zero_point"]) * base["scale"]
    return weight, {
        "elements": hard.numel(), "disagreement_count": int(disagreement.sum()),
        "member1_changed_count": int(changed.sum()),
        "soft_mean_vote_mismatch_count": soft_mismatches,
        "disagreement_rate": disagreement.float().mean().item(),
        "member1_changed_rate": changed.float().mean().item(),
    }, hard


def combine_activation(scales, zeros):
    scales, zeros = torch.stack(scales), torch.stack(zeros)
    if scales.shape[0] != 3 or zeros.shape[0] != 3:
        raise ValueError("Exactly three activation states are required")
    if (not torch.isfinite(scales).all() or not (scales > 0).all()
            or not torch.isfinite(zeros).all()):
        raise ValueError("Activation scales must be positive and all states finite")
    if not torch.equal(zeros, zeros.round()):
        raise ValueError("Activation zero points must be integral")
    values = scales.double()
    relative_std = values.std(0, correction=0) / values.mean(0)
    return values.log().mean(0).exp().to(scales.dtype), zeros.mean(0).round(), {
        "relative_std_mean": relative_std.mean().item(),
        "relative_std_max": relative_std.max().item(),
    }


def ordered_features(features, ids, labels, expected_ids, expected_labels):
    if not torch.equal(ids, expected_ids) or not torch.equal(labels, expected_labels):
        raise ValueError("FP reference / member sample IDs or label order differ")
    if (features.ndim != 2 or features.shape[0] != len(ids)
            or not torch.isfinite(features).all()
            or (features.norm(dim=-1) <= 0).any()):
        raise ValueError("Invalid image embeddings")
    return F.normalize(features.float(), dim=-1)


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        index = self.indices[offset]
        image, label = self.dataset[index]
        return image, label, index


def image_batches(dataset, indices, args):
    loader = DataLoader(
        IndexedSubset(dataset, indices), batch_size=args.calibration_batch_size,
        shuffle=False, num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.training_seed),
    )
    return tuple(images for images, _, _ in loader)


def _install_grids(model, grids):
    for name, (scale, zero) in grids.items():
        owner_name, _, parameter = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        if name == "visual.proj":
            scale, zero = scale.transpose(0, 1), zero.transpose(0, 1)
        setattr(owner, parameter + "_quantization_grid", WeightQuantizationGrid(3, scale, zero))


def _units(model):
    return ["visual.conv1"] + [
        name for name, _, _ in _clip_blocks(model.visual.transformer, "visual.transformer")
    ] + ["visual.proj"]


def _enable_completed(model, completed):
    for name, module in model.named_modules():
        if isinstance(module, AffineActivationQuantizer):
            module.enabled = any(
                name.startswith(unit + ".")
                or (unit == "visual.proj" and name == "visual.projection_input_quantizer")
                for unit in completed
            )
            module.qdrop_enabled = False


def check_text(model, original):
    expected = {key: value for key, value in original.state_dict().items()
                if not key.startswith("visual.")}
    actual = {key: value for key, value in model.state_dict().items()
              if not key.startswith("visual.")}
    if actual.keys() != expected.keys():
        raise ValueError("Text encoder acquired quantizers or different keys")
    if any(value.dtype != torch.float32 or not torch.equal(value.cpu(), expected[key].cpu())
           for key, value in actual.items()):
        raise ValueError("Text encoder is not the unchanged FP32 original")


def _verify(model, original):
    check_text(model, original)
    verify_clip_weight_quantization(model, 3, quantize_image=True, quantize_text=False)
    verify_clip_activation_quantization(model, 3, quantize_image=True, quantize_text=False)


def _cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_member(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "rounding_file" in payload:
        if payload["rounding_file"] != "rounding.pt":
            raise ValueError("Unexpected rounding sidecar filename")
        payload["rounding"] = torch.load(
            Path(path).with_name("rounding.pt"), map_location="cpu", weights_only=True
        )
    return payload


def _check_frozen_state(state, common, rounding_names):
    trainable = set(rounding_names) | {
        name + ".scale" for name, module in common.named_modules()
        if name.startswith("visual.") and isinstance(module, AffineActivationQuantizer)
    }
    for key, expected in common.state_dict().items():
        if key not in trainable and not torch.equal(state[key].cpu(), expected.cpu()):
            raise ValueError(f"{key}: a frozen state changed during member training")


def _validate_payload(payload, config, manifest, units):
    if payload["configuration"] != config or payload["indices"] != manifest:
        raise ValueError("Checkpoint configuration or calibration indices changed")
    completed = payload["completed"]
    if completed != units[:len(completed)]:
        raise ValueError("Checkpoint completed units are not a valid prefix")
    expected = {
        key for key in payload["state_dict"] if key.endswith("_quantization_grid.scale")
        and any(key.startswith(unit + ".")
                or (unit == "visual.proj" and key.startswith("visual.proj_"))
                for unit in completed)
    }
    expected = {key[:-len("_quantization_grid.scale")] for key in expected}
    if set(payload["rounding"]) != expected:
        raise ValueError("Checkpoint rounding sidecar does not match completed units")
    return completed


def _member_metadata(directory, config, completed, elapsed, complete):
    atomic_json(directory / "metadata.json", {
        "status": "complete" if complete else "partial",
        "configuration": config, "completed": completed, "elapsed_seconds": elapsed,
        "rounding_sidecar": "rounding.pt" if complete else "checkpoint.pt:rounding (partial)",
        "reparameterized_base": "../common.pt:model.state_dict()",
        "indices_file": "calibration_indices.json",
    })


def train_member(original, common, grids, dataset, manifest, config, args, deadline, *, device="cuda"):
    directory = args.save_root / f"member{manifest['seed'] + 1}"
    directory.mkdir(parents=True, exist_ok=True)
    indices = manifest_indices(dataset, manifest)
    index_file, checkpoint = directory / "calibration_indices.json", directory / "checkpoint.pt"
    if index_file.exists() and json.loads(index_file.read_text()) != manifest:
        raise ValueError(f"Existing indices differ: {index_file}")
    atomic_json(index_file, manifest)
    model = copy.deepcopy(common).to(device).eval().requires_grad_(False)
    units, completed, rounding, elapsed = _units(model), [], {}, 0.0
    if checkpoint.exists():
        # Only load locally generated, trusted checkpoints (PyTorch module/RNG payloads).
        payload = load_member(checkpoint)
        completed = _validate_payload(payload, config, manifest, units)
        model.load_state_dict(payload["state_dict"], strict=True)
        rounding, elapsed = payload["rounding"], payload["elapsed_seconds"]
        restore_rng(payload["rng"])
        del payload
    else:
        seed_training(args.training_seed)
    _enable_completed(model, completed)
    if completed == units:
        _verify(model, original)
        _check_frozen_state(model.state_dict(), common, rounding)
        _member_metadata(directory, config, completed, elapsed, True)
        del model
        return True
    batches = image_batches(dataset, indices, args)
    teacher = original.to(device)
    from clip import tokenize
    tokens = tokenize([f"a photo of a {name}" for name in CINIC_CLASSES]).to(device)
    block_map = {name: (block, weights) for name, block, weights in
                 _clip_blocks(model.visual.transformer, "visual.transformer")}
    for unit in units[len(completed):]:
        if time.monotonic() >= deadline:
            print(f"Time budget reached before {unit}; rerun the training cell to resume.")
            return False
        start = time.monotonic()
        if unit == "visual.proj":
            reconstruct_clip_projection(
                model, teacher, "image", batches, tokens, grids["visual.proj"],
                weight_bits=3, iterations=args.iterations, batch_size=args.batch_size,
                learning_rate=args.learning_rate, regularization=args.regularization,
                beta_start=20.0, beta_end=2.0, warmup_fraction=0.2,
                rounding_state=rounding, learn_activation_scales=True,
            )
        else:
            if unit == "visual.conv1":
                block, weights, dim = model.visual.conv1, {"weight": model.visual.conv1.weight}, 0
            else:
                block, weights = block_map[unit]
                dim = 1
            _reconstruct_block(
                model, teacher, "image", batches, tokens, unit, block, weights,
                weight_bits=3, iterations=args.iterations, batch_size=args.batch_size,
                learning_rate=args.learning_rate, regularization_weight=args.regularization,
                beta_start=20.0, beta_end=2.0, warmup_fraction=0.2, temperature=20.0,
                eps=0.0, weight_grids=grids, sample_dim=dim,
                rounding_state=rounding, learn_activation_scales=True,
            )
        elapsed += time.monotonic() - start
        completed.append(unit)
        if completed == units:
            _verify(model, original)
        state = _cpu_state(model)
        if completed == units:
            _check_frozen_state(state, common, rounding)
        payload = {
            "configuration": config, "indices": manifest, "state_dict": state,
            "rounding": rounding, "completed": list(completed), "rng": rng_state(),
            "elapsed_seconds": elapsed,
        }
        if completed == units:
            atomic_save(directory / "rounding.pt", payload.pop("rounding"))
            payload["rounding_file"] = "rounding.pt"
        atomic_save(checkpoint, payload)
        del state, payload
        _member_metadata(directory, config, completed, elapsed, completed == units)
        print(f"member{manifest['seed'] + 1}: {unit} saved; reconstruction {elapsed:.1f}s", flush=True)
    return True


def merge_members(common, original, config, args):
    paths = [args.save_root / f"member{member}/checkpoint.pt" for member in (1, 2, 3)]
    members = [load_member(path) for path in paths]
    if any(item["configuration"] != config or item["completed"] != _units(common)
           for item in members):
        raise ValueError("All three member checkpoints must be complete with identical settings")
    rounding_keys = members[0]["rounding"].keys()
    expected = set(common_name for common_name in common.state_dict()
                   if common_name.endswith("_quantization_grid.scale"))
    expected = {name[:-len("_quantization_grid.scale")] for name in expected}
    if any(set(item["rounding"]) != expected for item in members):
        raise ValueError("Missing or unexpected learned rounding sidecar entries")
    for item in members:
        _check_frozen_state(item["state_dict"], common, expected)
    soup = copy.deepcopy(common).cpu().eval()
    state = soup.state_dict()
    diagnostics, votes = {"weights": {}, "activations": {}}, {}
    for name in rounding_keys:
        records = [item["rounding"][name] for item in members]
        for item, record in zip(members, records):
            codes = (record["floor"] + record["hard_u"] + record["zero_point"]).clamp(0, 7)
            materialized = (codes - record["zero_point"]) * record["scale"]
            if not torch.equal(materialized, item["state_dict"][name]):
                raise ValueError(f"{name}: sidecar does not reconstruct the saved member weight")
        weight, report, hard = combine_rounding(records)
        state[name].copy_(weight)
        diagnostics["weights"][name], votes[name] = report, hard
        print(name, json.dumps(report), flush=True)
    for name, quantizer in soup.named_modules():
        if not isinstance(quantizer, AffineActivationQuantizer):
            continue
        scale_key, zero_key = name + ".scale", name + ".zero_point"
        scale, zero, report = combine_activation(
            [item["state_dict"][scale_key] for item in members],
            [item["state_dict"][zero_key] for item in members],
        )
        state[scale_key].copy_(scale)
        state[zero_key].copy_(zero)
        diagnostics["activations"][name] = report
        print(name, json.dumps(report), flush=True)
    rows = list(diagnostics["weights"].values())
    total = sum(row["elements"] for row in rows)
    diagnostics["overall"] = {
        "elements": total,
        "rounding_disagreement_rate": sum(row["disagreement_count"] for row in rows) / total,
        "member1_changed_rate": sum(row["member1_changed_count"] for row in rows) / total,
        "soft_mean_vote_mismatch_count": sum(row["soft_mean_vote_mismatch_count"] for row in rows),
    }
    _enable_completed(soup, _units(soup))
    _verify(soup, original)
    atomic_save(args.save_root / "soup.pt", {
        "state_dict": _cpu_state(soup), "configuration": config,
        "rounding_votes": votes, "diagnostics": diagnostics,
    })
    atomic_json(args.save_root / "diagnostics.json", diagnostics)
    print("OVERALL", json.dumps(diagnostics["overall"]), flush=True)
    models = []
    for item in members:
        model = copy.deepcopy(common).cpu().eval()
        model.load_state_dict(item["state_dict"], strict=True)
        _enable_completed(model, _units(model))
        _verify(model, original)
        models.append(model)
    return models, soup


def _features(model, loader, device):
    features, labels, ids = [], [], []
    model.to(device).eval()
    try:
        with torch.inference_mode():
            for images, target, sample_ids in loader:
                value = model.encode_image(images.to(device)).float().cpu()
                features.append(value)
                labels.append(target.cpu())
                ids.append(sample_ids.cpu())
    finally:
        model.cpu()
    return torch.cat(features), torch.cat(ids), torch.cat(labels)


def evaluation_datasets(root, preprocess):
    from torchvision.datasets import ImageFolder, STL10
    cinic = ImageFolder(root / "CINIC-10/test", transform=preprocess)
    imagenette = ImageFolder(root / "Imagenette/imagenette2-320/val", transform=preprocess)
    stl = STL10(root / "STL-10", split="test", download=False, transform=preprocess)
    if (tuple(cinic.classes) != CINIC_CLASSES or len(cinic) != 90000
            or imagenette.classes != sorted(IMAGENETTE_NAMES) or len(imagenette) != 3925
            or len(stl) != 8000):
        raise ValueError("Expected full CINIC-10 test / original Imagenette val / STL-10 test")
    return (
        ("CINIC-10 test", cinic, list(cinic.classes)),
        ("Imagenette val", imagenette, [IMAGENETTE_NAMES[key] for key in imagenette.classes]),
        ("STL-10 test", stl, list(stl.classes)),
    )


def evaluate(original, models, soup, preprocess, args, *, device="cuda"):
    from clip import tokenize
    rows = []
    for name, dataset, classes in evaluation_datasets(args.data_root, preprocess):
        indices = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(args.sample_seed)
        ).tolist()
        loader = DataLoader(
            IndexedSubset(dataset, indices), batch_size=args.evaluation_batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=torch.device(device).type == "cuda",
        )
        tokens = tokenize([f"a photo of a {label}" for label in classes])
        original.to(device)
        with torch.inference_mode():
            text = F.normalize(original.encode_text(tokens.to(device)).float(), dim=-1).cpu()
        reference, ids, labels = _features(original, loader, device)
        expected_labels = torch.tensor([
            int(dataset.labels[index] if hasattr(dataset, "labels") else dataset.targets[index])
            for index in indices
        ])
        reference = ordered_features(reference, ids, labels, torch.tensor(indices), expected_labels)
        embeddings, member_rows = [], []
        for index, model in enumerate([*models, soup]):
            features, current_ids, current_labels = _features(model, loader, device)
            features = ordered_features(features, current_ids, current_labels, ids, labels)
            row = {
                "model": f"member{index + 1}" if index < 3 else "soup",
                "dataset": name, "images": len(indices), "inference_cost": 1,
                "top1_percent": (features @ text.T).argmax(-1).eq(labels).float().mean().item() * 100,
                "cosine": (features * reference).sum(-1).mean().item(),
            }
            rows.append(row)
            if index < 3:
                embeddings.append(features)
                member_rows.append(row)
        ensemble = ordered_features(torch.stack(embeddings).mean(0), ids, labels, ids, labels)
        rows.append({
            "model": "output ensemble", "dataset": name, "images": len(indices),
            "inference_cost": 3,
            "top1_percent": (ensemble @ text.T).argmax(-1).eq(labels).float().mean().item() * 100,
            "cosine": (ensemble * reference).sum(-1).mean().item(),
        })
        summary = {"model": "member mean +/- std", "dataset": name, "inference_cost": 1}
        for metric in ("top1_percent", "cosine"):
            values = torch.tensor([row[metric] for row in member_rows], dtype=torch.float64)
            summary[metric] = values.mean().item()
            summary[metric + "_std"] = values.std(correction=0).item()
        rows.append(summary)
        atomic_save(args.save_root / (name.split()[0].lower() + "_evaluation_order.pt"), {
            "sample_seed": args.sample_seed, "ids": ids, "labels": labels,
        })
        atomic_json(args.save_root / "evaluation.json", rows)
    return rows


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--save_root", type=Path, default=Path("/content/models/ls_vit_bagging_rounding"))
    result.add_argument("--data_root", type=Path, default=Path("/content/drive/MyDrive/Embedded_AI/data"))
    result.add_argument("--original_checkpoint", type=Path,
                        default=Path("/content/drive/MyDrive/Embedded_AI/models/ViT-B-32.pt"))
    result.add_argument("--calib_seed", type=int, nargs=3, default=[0, 1, 2],
                        help="Member calibration/optimization sample seeds, not training RNG seeds")
    result.add_argument("--calib_exclude_index_files", type=Path, nargs="*", default=[])
    result.add_argument("--training_seed", type=int, default=42)
    result.add_argument("--sample_seed", type=int, default=42)
    result.add_argument("--iterations", type=int, default=20000)
    result.add_argument("--batch_size", type=int, default=16)
    result.add_argument("--calibration_batch_size", type=int, default=64)
    result.add_argument("--evaluation_batch_size", type=int, default=64)
    result.add_argument("--learning_rate", type=float, default=1e-3)
    result.add_argument("--regularization", type=float, default=0.01)
    result.add_argument("--workers", type=int, default=2)
    result.add_argument("--max_seconds", type=float, default=36000,
                        help="Soft invocation budget checked between reconstruction units")
    result.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    return result


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; select a Colab GPU runtime")
    if args.calib_seed != [0, 1, 2]:
        raise ValueError("Use member sample seeds 0,1,2; training RNG is separately fixed")
    if (min(args.iterations, args.batch_size, args.calibration_batch_size,
            args.evaluation_batch_size) < 1 or args.workers < 0
            or not 0 < args.max_seconds < float("inf")
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.regularization) or args.regularization < 0):
        raise ValueError("Invalid batch, iteration, worker or time-budget setting")
    if not args.original_checkpoint.is_file():
        raise FileNotFoundError(args.original_checkpoint)
    deadline = time.monotonic() + args.max_seconds
    print(f"WARNING: {args.save_root} is Colab-local and disappears when the runtime is deleted.")
    from clip import load, tokenize
    from torchvision.datasets import ImageFolder
    original, preprocess = load(str(args.original_checkpoint), device="cpu", jit=False)
    original = original.float().eval().requires_grad_(False)
    if (original.visual.input_resolution != 224
            or tuple(original.visual.conv1.weight.shape) != (768, 3, 32, 32)
            or len(original.visual.transformer.resblocks) != 12
            or tuple(original.visual.proj.shape) != (768, 512)):
        raise ValueError("Expected the original OpenAI CLIP ViT-B/32")
    dataset = ImageFolder(args.data_root / "CINIC-10/valid", transform=preprocess)
    if tuple(dataset.classes) != CINIC_CLASSES or len(dataset) != 90000:
        raise ValueError("Expected canonical CINIC-10 valid (90,000 images)")
    excluded = set()
    for path in args.calib_exclude_index_files:
        excluded.update(manifest_indices(dataset, json.loads(path.read_text())))
    manifests = []
    for seed in args.calib_seed:
        indices = select_indices(dataset, 1024, seed, excluded)
        manifests.append(sample_manifest(dataset, indices, seed, "member optimization"))
        excluded.update(indices)
    common_indices = select_indices(dataset, 128, args.training_seed, excluded)
    common_manifest = sample_manifest(dataset, common_indices, args.training_seed, "shared grid")
    code = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for filename in (
        "quant/bagging_rounding.py", "quant/ls_vit.py", "quant/activation_quant.py",
        "clip/model.py", "clip/clip.py", "clip/simple_tokenizer.py",
        "caching/combination_runner.py",
    ):
        code.update((root / filename).read_bytes())
    config = {
        "schema": 2, "weight_bits": 3, "activation_bits": 3, "patch_input_bits": 8,
        "quantize_image": True, "quantize_text": False,
        "training_seed": args.training_seed, "iterations": args.iterations,
        "batch_size": args.batch_size, "calibration_batch_size": args.calibration_batch_size,
        "learning_rate": args.learning_rate, "regularization": args.regularization,
        "beta_start": 20.0, "beta_end": 2.0, "warmup_fraction": 0.2,
        "temperature": 20.0, "eps": 0.0, "qdrop": 0.5, "token_wise": True,
        "trainable": "rounding alpha and activation scale; weight grid/reparameterization/ZP frozen",
        "learn_activation_scales": True, "activation_learning_rate": 4e-5,
        "activation_scheduler": "CosineAnnealingLR(T_max=iterations, eta_min=0.0)",
        "sampling_policy": "class-balanced total; seeded remainder classes; per-class seed+label",
        "shared_grid_policy": "128 separate valid images excluded from all 3 x 1024 member subsets",
        "source_sha256": code.hexdigest(),
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "original_checkpoint": str(args.original_checkpoint.resolve()),
        "original_checkpoint_bytes": args.original_checkpoint.stat().st_size,
        "original_checkpoint_mtime_ns": args.original_checkpoint.stat().st_mtime_ns,
        "preprocess": re.sub(r" at 0x[0-9a-fA-F]+", "", str(preprocess)),
        "members": manifests, "shared_grid_indices": common_manifest,
    }
    args.save_root.mkdir(parents=True, exist_ok=True)
    common_file = args.save_root / "common.pt"
    if common_file.exists():
        payload = torch.load(common_file, map_location="cpu", weights_only=False)
        if payload["configuration"] != config:
            raise ValueError("Shared-grid checkpoint provenance/configuration changed; use a fresh SAVE_ROOT")
        common, grids = payload["model"], payload["grids"]
        del payload
    else:
        if args.phase == "evaluate":
            raise FileNotFoundError(common_file)
        seed_training(args.training_seed)
        common = copy.deepcopy(original).to("cuda")
        grids = prepare_clip_quantization(
            common, image_batches(dataset, common_indices, args),
            tokenize([f"a photo of a {name}" for name in CINIC_CLASSES]).to("cuda"),
            3, 3, token_wise=True, quantize_image=True, quantize_text=False,
        )
        _install_grids(common, grids)
        common.cpu()
        grids = {key: tuple(value.detach().cpu() for value in pair) for key, pair in grids.items()}
        atomic_save(common_file, {"model": common, "grids": grids, "configuration": config})
    atomic_json(args.save_root / "common_calibration_indices.json", common_manifest)
    atomic_json(args.save_root / "configuration.json", config)
    check_text(common, original)
    if args.phase != "evaluate":
        for manifest in manifests:
            if not train_member(original, common, grids, dataset, manifest, config, args, deadline):
                raise TimeoutError("Saved completed units; rerun the training cell. No soup/evaluation was run.")
    if args.phase == "train":
        return None
    original.cpu()
    models, soup = merge_members(common, original, config, args)
    return evaluate(original, models, soup, preprocess, args)


if __name__ == "__main__":
    run(parser().parse_args())
