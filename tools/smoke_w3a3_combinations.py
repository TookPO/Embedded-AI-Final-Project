"""Colab-only integration smoke and activation-scale diagnostics.

Match the failed full run's 20,000 reconstruction iterations, without pruning
or 90,000-image inference (test images are hashed for the same overlap exclusion):

cd /content && python3 -m tools.smoke_w3a3_combinations \\
    --quant-only FIMA-Q LS-ViT --iterations 20000 \\
    --calibration-samples 128 --optimization-samples 1024 --test-per-class 9000 \\
    --batch-size 16 --calibration-batch-size 16 --fima-rank 5

The default two-iteration smoke, or 2,000 iterations, may not reproduce this
20,000-iteration failure. The quant-only methods run independently, even on failure.
"""

import argparse
import gc
import hashlib
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torchvision.datasets import ImageFolder

import clip
from caching import combination_runner as runner
from quant.activation_quant import (
    WeightQuantizationGrid,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)
from quant.baseline.rtn import quantize_rtn


PAIRS = (
    ("SnapViT", "APHQ-ViT"),
    ("SnapViT", "FIMA-Q"),
    ("SnapViT", "LS-ViT"),
    ("CORP", "APHQ-ViT"),
    ("CORP", "FIMA-Q"),
    ("CORP", "LS-ViT"),
)
ORDERS = ("quant_then_pruning",)
SEED = 42


def prepare_data(
    root, preprocess, *, calibration_samples=20, optimization_samples=40,
    test_per_class=2, calibration_batch_size=2,
):
    valid_root, test_root = root / "valid", root / "test"
    if not valid_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            f"Missing CINIC-10 data: expected {valid_root}/<class> and {test_root}/<class>"
        )
    valid = ImageFolder(valid_root, transform=preprocess)
    test = ImageFolder(test_root, transform=preprocess)
    if tuple(valid.classes) != runner.CIFAR10_CLASSES or tuple(test.classes) != runner.CIFAR10_CLASSES:
        raise ValueError("CINIC-10 valid and test class names do not match the runner")
    transform = str(preprocess)
    eval_indices = runner._class_balanced_indices(test, test_per_class, SEED + 100_000)
    evaluation_id, evaluation_manifest = runner._subset_identity(
        test, eval_indices, "test", test_per_class, SEED + 100_000, transform
    )
    hashes = {sample["sha256"] for sample in evaluation_manifest["samples"]}
    subsets = {}
    for name, count in (("calibration", calibration_samples), ("optimization", optimization_samples)):
        images, identity, manifest, audit = runner._prepare_balanced_valid_subset(
            valid, count, SEED, transform, hashes, evaluation_id, calibration_batch_size, 0
        )
        subsets[name] = (images, identity, manifest)
        print(f"{name}: {count} valid images; {audit['initial_overlapping_sample_count']} test overlaps replaced")
    tokens = clip.tokenize([f"a photo of a {name}" for name in runner.CIFAR10_CLASSES])
    manifest = {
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
        runner._loader(test, eval_indices, 2, 0), manifest,
    )


def check_model(model, images, tokens):
    model.eval()
    verify_clip_activation_quantization(model, 3)
    verify_clip_weight_quantization(model, 3)
    linear_count = 0
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        grid = getattr(layer, "weight_quantization_grid", None)
        if not isinstance(grid, WeightQuantizationGrid) or grid.bits != 3:
            raise AssertionError(f"{name}: missing W3 weight grid")
        if not grid.verify(layer.weight)["valid"]:
            raise AssertionError(f"{name}: weight is not on the saved W3 grid")
        codes = (layer.weight.detach().to(grid.scale.dtype) / grid.scale).round() + grid.zero_point
        if (codes < 0).any().item() or (codes > 7).any().item() or codes.unique().numel() > 8:
            raise AssertionError(f"{name}: invalid W3 integer codes")
        linear_count += 1
    if not linear_count:
        raise AssertionError("No quantized Linear layers found")
    with torch.no_grad():
        logits = model(images, tokens)[0].detach().cpu()
    if not torch.isfinite(logits).all().item():
        raise AssertionError("CLIP logits are not finite")
    return logits


def check_result_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["configuration"]["weight_bits"] != 3 or data["configuration"]["activation_bits"] != 3:
        raise AssertionError(f"{path}: configuration does not record W3A3")
    if data["Run quantization precision"] != {"weight_bits": 3, "activation_bits": 3}:
        raise AssertionError(f"{path}: result does not record W3A3")
    if data["status"] != "complete":
        raise AssertionError(f"{path}: result is not complete")


def config():
    return {
        "model_name": "ViT-B/32", "seed": SEED, "pruning_ratio": 0.25,
        "main_quant_method": None,
        "weight_bits": 3, "activation_bits": 3, "quant_iterations": 2,
        "method_batch_size": 2, "fima_rank": 1, "warmup": 0, "trials": 1,
        "snapvit_evolution_steps": 1, "snapvit_population_size": 2,
        "corp_lambda_reg": 1e-3,
        "pruning_options": {
            name: {"pruning_ratio": 0.25, "method_batch_size": 2}
            for name in ("CORP", "SnapViT")
        },
        "quantization_options": {
            name: {"weight_bits": 3, "activation_bits": 3, "iterations": 2}
            for name in ("APHQ-ViT", "FIMA-Q", "LS-ViT")
        },
        "smoke_sample_counts": {"calibration": 20, "optimization": 40, "test": 20},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/content/data/CINIC-10"))
    parser.add_argument("--cache-root", type=Path, default=Path("/content/smoke_cache"))
    parser.add_argument("--project-root", type=Path, default=Path("/content"))
    parser.add_argument(
        "--quant-only", nargs="+", choices=("APHQ-ViT", "FIMA-Q", "LS-ViT"),
        help="Diagnose only these quantizers; skip RTN, pruning and dataset-wide metrics",
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--calibration-samples", type=int, default=20)
    parser.add_argument("--optimization-samples", type=int, default=40)
    parser.add_argument(
        "--test-per-class", type=int, default=2,
        help="Test images per class used for byte-overlap exclusion; full run uses 9000",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Reconstruction minibatch size")
    parser.add_argument("--calibration-batch-size", type=int, default=2)
    parser.add_argument("--fima-rank", type=int, default=1)
    parser.add_argument(
        "--main-quant", choices=("APHQ-ViT", "FIMA-Q", "LS-ViT"),
        help="Also persist and verify the selected quant-only model artifact",
    )
    parser.add_argument(
        "--only", type=lambda value: value.replace("+", "/"),
        choices=("RTN",) + tuple(
            f"{order}/{prune}/{quant}" for order in ORDERS for prune, quant in PAIRS
        ),
        help="Run RTN or one combination, e.g. quant_then_pruning/SnapViT/FIMA-Q",
    )
    args = parser.parse_args()
    if args.quant_only and (args.only or args.main_quant):
        parser.error("--quant-only cannot be combined with --only or --main-quant")
    for name in (
        "iterations", "calibration_samples", "optimization_samples", "test_per_class",
        "batch_size", "calibration_batch_size", "fima_rank",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.main_quant and args.only is not None:
        selected_quant = args.only.rsplit("/", 1)[-1]
        if args.only == "RTN" or selected_quant != args.main_quant:
            raise ValueError("--only must select a pruning combination using --main-quant")
    if not (args.data_root / "valid").is_dir() or not (args.data_root / "test").is_dir():
        raise FileNotFoundError(f"Expected CINIC-10 valid/ and test/ folders at {args.data_root}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: connect a Colab GPU")
    device = torch.device("cuda")
    args.cache_root.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix="w3a3-", dir=args.cache_root))
    print(f"Isolated smoke cache: {run_root}", flush=True)
    runner._seed_everything(SEED)
    code = runner._source_fingerprint(args.project_root)
    runtime = {
        "pytorch": str(torch.__version__), "cuda": torch.version.cuda,
        "device_type": device.type, "device_name": torch.cuda.get_device_name(device),
    }
    baseline, fingerprint, preprocess = runner._load_or_create_base(
        run_root, "ViT-B/32", device, code, runtime
    )
    calibration, optimization, tokens, loader, subset = prepare_data(
        args.data_root, preprocess, calibration_samples=args.calibration_samples,
        optimization_samples=args.optimization_samples, test_per_class=args.test_per_class,
        calibration_batch_size=args.calibration_batch_size,
    )
    probe_images = next(iter(loader))[0].to(device)
    device_tokens = tokens.to(device)
    options = config()
    options.update({
        "quant_iterations": args.iterations, "method_batch_size": args.batch_size,
        "fima_rank": args.fima_rank, "calibration_batch_size": args.calibration_batch_size,
        "smoke_sample_counts": {
            "calibration": args.calibration_samples, "optimization": args.optimization_samples,
            "test": args.test_per_class * len(runner.CIFAR10_CLASSES),
        },
        "quant_only": args.quant_only,
    })
    for method_options in options["quantization_options"].values():
        method_options["iterations"] = args.iterations
    for method_options in options["pruning_options"].values():
        method_options["method_batch_size"] = args.batch_size
    options["main_quant_method"] = args.main_quant
    options["runtime_fingerprint"] = runtime
    common = {
        "model_name": "ViT-B/32", "runtime_fingerprint": runtime,
        "base_weights_fingerprint": fingerprint, "code_fingerprint": code,
        "calibration_subset_id": subset["calibration_id"],
        "optimization_subset_id": subset["optimization_id"],
        "evaluation_subset_id": subset["evaluation_id"],
        "class_tokens_sha256": subset["class_tokens_sha256"],
        "subset_manifest": subset, "seed": SEED, "preprocess": str(preprocess),
        "class_names": list(runner.CIFAR10_CLASSES),
    }
    records = []
    shared_quantization_hashes = {}
    main_quant_artifacts = {}
    print(
        f"Reconstruction: {args.iterations} iterations, batch={args.batch_size}, "
        f"FIMA rank={args.fima_rank}; test overlap check={args.test_per_class}/class",
        flush=True,
    )

    def run_case(name, operation, success_status="PASS"):
        start = time.perf_counter()
        try:
            detail = operation()
            status = success_status
        except Exception as error:
            status = "FAIL"
            detail = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        seconds = time.perf_counter() - start
        records.append({"case": name, "status": status, "seconds": seconds, "detail": detail})
        print(f"{status} {name} ({seconds:.1f}s): {detail}", flush=True)

    def baseline_case():
        model = quantize_rtn(
            baseline, weight_bits=3, activation_bits=3,
            calibration_images=calibration, calibration_tokens=tokens,
        ).eval()
        before = check_model(model, probe_images, device_tokens)
        path = run_root / "rtn.pt"
        runner._save_payload(path, {"model": model})
        del model
        loaded = runner._load_payload(path, device)["model"].to(device).eval()
        after = check_model(loaded, probe_images, device_tokens)
        torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-6)
        labels = {
            "label": "RTN", "pruning_method": "none",
            "image_weight_setting": "W3 fake", "text_weight_setting": "W3 fake",
            "quantization_module_scope": runner._quantization_scopes("FIMA-Q"),
            "final_fake_quant_grid_status": "verified",
            "activation_setting": "A3 fake; patch A8",
            "calibration_subset_id": subset["calibration_id"],
            "optimization_subset_id": subset["optimization_id"],
            "evaluation_subset_id": subset["evaluation_id"],
        }
        result = runner._metrics(loaded, baseline, loader, tokens, device, options, run_root, labels)
        result_path = run_root / "rtn-result.json"
        runner._atomic_json(result_path, {"configuration": options, **result})
        check_result_json(result_path)
        return "W3A3, finite logits and cache round-trip"

    if not args.quant_only and (args.only is None or args.only == "RTN"):
        run_case("RTN", baseline_case)

    def quantizer_case(quant):
        runner._seed_everything(SEED)
        model = runner._run_quantizer(
            quant, baseline, calibration, optimization, tokens, options,
        ).eval()
        before = check_model(model, probe_images, device_tokens)
        path = run_root / f"quant-only-{quant}.pt"
        runner._save_payload(path, {"model": model})
        del model
        loaded = runner._load_payload(path, device)["model"].to(device).eval()
        after = check_model(loaded, probe_images, device_tokens)
        torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-6)
        return "quantization only: W3A3, finite logits and cache round-trip; no pruning"

    def combination_case(order, prune, quant):
        before_save = {}
        original_save = runner._save_completed_stage

        def capture_stage(path, metadata_path, model, metadata):
            if metadata["stage_number"] == 2:
                before_save["logits"] = check_model(model, probe_images, device_tokens)
            return original_save(path, metadata_path, model, metadata)

        with patch.object(runner, "_save_completed_stage", side_effect=capture_stage):
            result = runner._experiment(
                baseline, baseline, order, prune, quant, calibration, optimization,
                tokens, loader, device, options, run_root, common, code,
                args.main_quant,
            )
        if result.get("status") != "complete":
            raise RuntimeError(
                f"stage {result.get('failed_stage')} {result.get('failed_method')}: "
                f"{result.get('error_type')}: {result.get('error')}"
            )
        directory = run_root / "experiments" / result["experiment_id"]
        check_result_json(directory / "experiment_result.json")
        result_json = json.loads((directory / "experiment_result.json").read_text(encoding="utf-8"))
        shared_stage = result_json["shared_quantization_stage"]
        shared_stage_path = run_root / shared_stage["path"]
        shared_stage_metadata = json.loads(
            shared_stage_path.with_suffix(".json").read_text(encoding="utf-8")
        )
        if runner._file_hash(shared_stage_path) != shared_stage["sha256"]:
            raise AssertionError("Shared quantization stage checksum does not match the result")
        if shared_stage_metadata["model_sha256"] != shared_stage["sha256"]:
            raise AssertionError("Shared quantization stage checksum does not match its metadata")
        if shared_stage_metadata["shared_quantization_id"] != shared_stage["id"]:
            raise AssertionError("Shared quantization stage ID does not match its metadata")
        if shared_stage_metadata["method"] != quant:
            raise AssertionError("Shared quantization stage uses a different quantizer")
        previous_hash = shared_quantization_hashes.setdefault(quant, shared_stage["sha256"])
        if previous_hash != shared_stage["sha256"]:
            raise AssertionError(f"{quant} did not reuse one shared quantization stage")
        if quant == args.main_quant:
            artifact = result_json.get("main_quant_artifact")
            if not artifact:
                raise AssertionError("Selected main-quant artifact is missing from result JSON")
            artifact_model_path = run_root / artifact["model_file"]
            artifact_state_path = run_root / artifact["state_dict_file"]
            artifact_metadata_path = run_root / artifact["metadata_file"]
            if runner._file_hash(artifact_model_path) != shared_stage["sha256"]:
                raise AssertionError("Main-quant model file differs from its shared stage")
            if artifact["model_sha256"] != shared_stage["sha256"]:
                raise AssertionError("Main-quant model SHA differs from its shared stage")
            if runner._file_hash(artifact_state_path) != artifact["state_dict_sha256"]:
                raise AssertionError("Main-quant state_dict checksum mismatch")
            artifact_metadata = json.loads(artifact_metadata_path.read_text(encoding="utf-8"))
            if (artifact_metadata["shared_quantization_stage_id"] != shared_stage["id"]
                    or artifact_metadata["shared_quantization_stage_sha256"] != shared_stage["sha256"]
                    or artifact_metadata["method"] != args.main_quant
                    or artifact_metadata["weight_bits"] != 3
                    or artifact_metadata["activation_bits"] != 3):
                raise AssertionError("Main-quant metadata does not match the shared W3A3 stage")
            quantized_main = runner._load_payload(artifact_model_path, device)["model"].to(device).eval()
            check_model(quantized_main, probe_images, device_tokens)
            saved_state = torch.load(artifact_state_path, map_location=device, weights_only=False)
            current_state = quantized_main.state_dict()
            if saved_state.keys() != current_state.keys() or any(
                not torch.equal(saved_state[name], current_state[name])
                for name in current_state
            ):
                raise AssertionError("Main-quant state_dict differs from its model payload")
            prior_artifact = main_quant_artifacts.setdefault(args.main_quant, artifact)
            if prior_artifact != artifact:
                raise AssertionError("Main-quant artifact differs across pruning combinations")
        elif "main_quant_artifact" in result_json:
            raise AssertionError("A non-selected quantization method exported a main-quant artifact")
        if "logits" not in before_save:
            raise AssertionError("Final stage was not saved; smoke cache must be fresh")
        stage_path = directory / "stage_2.pt"
        stage_metadata = json.loads((directory / "stage_2.json").read_text(encoding="utf-8"))
        if stage_metadata["input_model_sha256"] != shared_stage["sha256"]:
            raise AssertionError("Pruning stage did not consume the shared quantized model")
        if stage_metadata["shared_quantization_stage_id"] != shared_stage["id"]:
            raise AssertionError("Pruning stage metadata lost the shared quantization ID")
        if stage_metadata["shared_quantization_stage_sha256"] != shared_stage["sha256"]:
            raise AssertionError("Pruning stage metadata lost the shared quantization checksum")
        if runner._file_hash(stage_path) != stage_metadata["model_sha256"]:
            raise AssertionError("Final stage checksum does not match the saved metadata")
        loaded = runner._load_payload(stage_path, device)["model"].to(device).eval()
        after = check_model(loaded, probe_images, device_tokens)
        torch.testing.assert_close(after, before_save["logits"], rtol=1e-5, atol=1e-6)
        if order == "quant_then_pruning" and prune == "CORP":
            if "requantization" not in result["Post-pruning quantization"]:
                raise AssertionError("CORP requantization is not recorded")
        return "W3A3, finite logits and cache round-trip"

    for quant in args.quant_only or ():
        run_case(f"quant-only / {quant}", lambda quant=quant: quantizer_case(quant))
    for order in (() if args.quant_only else ORDERS):
        for prune, quant in PAIRS:
            if args.only is not None and args.only != f"{order}/{prune}/{quant}":
                continue
            name = f"{order} / {prune} + {quant}"
            run_case(name, lambda order=order, prune=prune, quant=quant:
                     combination_case(order, prune, quant))
    summary = run_root / "smoke-summary.json"
    runner._atomic_json(summary, {
        "configuration": options,
        "subset_ids": {
            "calibration": subset["calibration_id"],
            "optimization": subset["optimization_id"],
            "evaluation_overlap": subset["evaluation_id"],
        },
        "code_fingerprint": code,
        "main_quant_artifacts": main_quant_artifacts,
        "cases": records,
    })
    print("\nSmoke summary:")
    for record in records:
        print(f"{record['status']:4} {record['seconds']:8.1f}s {record['case']}: {record['detail']}")
    print(f"Saved: {summary}")
    if any(record["status"] == "FAIL" for record in records):
        sys.exit(1)


if __name__ == "__main__":
    main()
