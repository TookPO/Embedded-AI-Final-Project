"""Small synthetic CPU checks; no downloads, real-model training, or dataset reads."""

import copy
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from clip.model import CLIP
from quant.activation_quant import (
    AffineActivationQuantizer, LearnedWeightQuantizer,
    prepare_clip_quantization, reconstruct_clip_projection,
)
from quant.bagging_rounding import (
    IndexedSubset, _check_frozen_state, _enable_completed, _install_grids, _units, _validate_payload,
    atomic_save, check_text, combine_activation, combine_rounding,
    evaluate, load_member, manifest_indices, merge_members, ordered_features, parser,
    restore_rng, rng_state, run, sample_manifest, seed_training, select_indices,
    train_member,
)
from quant.ls_vit import _clip_blocks, _reconstruct_block


torch.set_num_threads(1)


class BaggingChecks(unittest.TestCase):
    def test_disjoint_sampling_and_manifest_exclusions(self):
        class Dataset:
            root, classes = "/valid", [f"class{label}" for label in range(10)]
            samples = [(f"/valid/{index}.png", index // 400) for index in range(4000)]

            def __len__(self):
                return len(self.samples)

        dataset = Dataset()
        state = random.getstate()
        excluded, groups = set(range(17)), []
        for seed in range(3):
            indices = select_indices(dataset, 1024, seed, excluded)
            self.assertEqual(indices, select_indices(dataset, 1024, seed, excluded))
            counts = Counter(dataset.samples[index][1] for index in indices)
            extra = set(random.Random(seed).sample(range(10), 4))
            self.assertEqual(counts, Counter({label: 102 + (label in extra) for label in range(10)}))
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(indices, sorted(indices))
            self.assertFalse(excluded.intersection(indices))
            groups.append(indices)
            excluded.update(indices)
        common = select_indices(dataset, 128, 42, excluded)
        extra = set(random.Random(42).sample(range(10), 8))
        self.assertEqual(Counter(dataset.samples[index][1] for index in common),
                         Counter({label: 12 + (label in extra) for label in range(10)}))
        self.assertFalse(excluded.intersection(common))
        self.assertEqual(state, random.getstate())
        manifest = sample_manifest(dataset, groups[0], 0, "member optimization")
        restored = manifest_indices(dataset, json.loads(json.dumps(manifest)))
        self.assertEqual(restored, groups[0])
        self.assertFalse(set(select_indices(dataset, 1024, 1, restored)).intersection(restored))
        manifest["samples"][0]["path"] = "changed.png"
        with self.assertRaisesRegex(ValueError, "enumeration"):
            manifest_indices(dataset, manifest)
        with self.assertRaises(ValueError):
            select_indices(dataset, 4001, 0)
        with self.assertRaisesRegex(ValueError, "Class class0"):
            select_indices(dataset, 128, 42, range(395))

    def test_export_preserves_saturation_and_projection_orientation(self):
        rounder = LearnedWeightQuantizer(
            torch.tensor([[-100.0, 0.25], [0.25, 100.0]]), 3,
            (torch.ones(2, 1), torch.full((2, 1), 3.0)),
        )
        with torch.no_grad():
            rounder.alpha.fill_(-1)
            lower = rounder(hard=True).clone()
            rounder.alpha[0, 0] = 1
            upper = rounder(hard=True).clone()
        self.assertEqual(lower[0, 0], upper[0, 0])
        record = rounder.export_rounding()
        self.assertTrue(record["hard_u"][0, 0])
        self.assertEqual(record["floor"][0, 0], -100)
        codes = (record["floor"] + record["hard_u"] + record["zero_point"]).clamp(0, 7)
        self.assertTrue(torch.equal((codes - record["zero_point"]) * record["scale"], upper))
        transposed = rounder.export_rounding(transpose=True)
        for key in ("hard_u", "soft_h", "floor", "scale", "zero_point"):
            self.assertTrue(torch.equal(record[key].T, transposed[key]))

    def test_hard_vote_clamp_and_soft_disagreement(self):
        records = []
        for values in ([0, 1, 0, 1], [1, 0, 1, 1], [1, 0, 0, 1]):
            hard = torch.tensor([values], dtype=torch.bool)
            records.append({
                "hard_u": hard, "soft_h": hard.float() * 0.8 + 0.1,
                "floor": torch.tensor([[-10.0, -1.0, 6.0, 1.0]]),
                "scale": torch.tensor([[2.0]]), "zero_point": torch.tensor([[3.0]]),
                "levels": 7,
            })
        weight, report, hard = combine_rounding(records)
        self.assertTrue(torch.equal(hard, torch.tensor([[True, False, False, True]])))
        self.assertTrue(torch.equal(weight, torch.tensor([[-6.0, -2.0, 8.0, 4.0]])))
        self.assertEqual(report["disagreement_count"], 3)
        self.assertEqual(report["member1_changed_count"], 2)
        records[0]["soft_h"][0, 1] = 0.99
        records[1]["soft_h"][0, 1] = 0.49
        records[2]["soft_h"][0, 1] = 0.49
        self.assertEqual(combine_rounding(records)[1]["soft_mean_vote_mismatch_count"], 1)
        records[2]["scale"] = torch.tensor([[3.0]])
        with self.assertRaisesRegex(ValueError, "Different scale"):
            combine_rounding(records)

    def test_activation_geomean_zero_rounding_and_relative_std(self):
        scale, zero, report = combine_activation(
            [torch.tensor([1.0]), torch.tensor([4.0]), torch.tensor([16.0])],
            [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([1.0])],
        )
        torch.testing.assert_close(scale, torch.tensor([4.0]))
        torch.testing.assert_close(zero, torch.tensor([1.0]))
        expected = torch.tensor([1.0, 4.0, 16.0]).std(correction=0) / 7
        self.assertAlmostEqual(report["relative_std_mean"], expected.item())
        with self.assertRaisesRegex(ValueError, "positive"):
            combine_activation([torch.tensor([0.0])] * 3, [torch.tensor([1.0])] * 3)

    def test_order_and_rng_resume_checks(self):
        features, ids, labels = torch.eye(3), torch.tensor([2, 0, 1]), torch.tensor([1, 1, 0])
        torch.testing.assert_close(ordered_features(features, ids, labels, ids, labels), features)
        with self.assertRaisesRegex(ValueError, "order"):
            ordered_features(features, ids.flip(0), labels, ids, labels)
        with self.assertRaisesRegex(ValueError, "order"):
            ordered_features(features, ids, labels.flip(0), ids, labels)
        seed_training(42)
        saved = rng_state()
        first = torch.rand(3), random.random()
        restore_rng(saved)
        self.assertTrue(torch.equal(first[0], torch.rand(3)))
        self.assertEqual(first[1], random.random())
        payload = {
            "configuration": {"iterations": 2}, "indices": {"seed": 0},
            "completed": ["visual.conv1"], "rounding": {"visual.conv1.weight": {}},
            "state_dict": {"visual.conv1.weight_quantization_grid.scale": torch.ones(1)},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            atomic_save(path, payload)
            loaded = torch.load(path, weights_only=False)
            self.assertEqual(
                _validate_payload(loaded, {"iterations": 2}, {"seed": 0}, ["visual.conv1", "visual.proj"]),
                ["visual.conv1"],
            )
            with self.assertRaisesRegex(ValueError, "configuration"):
                _validate_payload(loaded, {"iterations": 3}, {"seed": 0}, ["visual.conv1"])
        args = parser().parse_args(["--calib_seed", "0", "1", "2",
                                    "--calib_exclude_index_files", "a.json", "b.json"])
        self.assertEqual(args.calib_seed, [0, 1, 2])
        self.assertEqual(args.calib_exclude_index_files, [Path("a.json"), Path("b.json")])
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(args)

    def test_tiny_clip_reconstruction_export_and_resume(self):
        seed_training(42)
        original = CLIP(
            embed_dim=8, image_resolution=4, vision_layers=1, vision_width=64,
            vision_patch_size=2, context_length=5, vocab_size=32,
            transformer_width=64, transformer_heads=1, transformer_layers=1,
        ).float().eval().requires_grad_(False)
        images = (torch.randn(4, 3, 4, 4),)
        tokens = torch.tensor([[1, 4, 31, 0, 0], [1, 5, 6, 31, 0]])
        common = copy.deepcopy(original)
        grids = prepare_clip_quantization(
            common, images, tokens, 3, 3, token_wise=True,
            quantize_image=True, quantize_text=False,
        )
        _install_grids(common, grids)
        model = copy.deepcopy(common)
        scales = {name: module.scale.detach().clone() for name, module in model.named_modules()
                  if isinstance(module, AffineActivationQuantizer)}
        rounding = {}
        blocks = [("visual.conv1", model.visual.conv1, {"weight": model.visual.conv1.weight}, 0)]
        blocks += [(name, block, weights, 1) for name, block, weights in
                   _clip_blocks(model.visual.transformer, "visual.transformer")]
        for name, block, weights, dim in blocks:
            _reconstruct_block(
                model, original, "image", images, tokens, name, block, weights,
                weight_bits=3, iterations=2, batch_size=2, learning_rate=1e-3,
                regularization_weight=0.01, beta_start=20.0, beta_end=2.0,
                warmup_fraction=0.2, temperature=20.0, eps=0.0, weight_grids=grids,
                sample_dim=dim, rounding_state=rounding, learn_activation_scales=True,
            )
        # Resume into a fresh shared-base model at an actual unit boundary.
        restored = copy.deepcopy(common)
        restored.load_state_dict(model.state_dict(), strict=True)
        _enable_completed(restored, [name for name, _, _, _ in blocks])
        with torch.no_grad():
            torch.testing.assert_close(restored.encode_image(images[0]), model.encode_image(images[0]))
        reconstruct_clip_projection(
            restored, original, "image", images, tokens, grids["visual.proj"],
            weight_bits=3, iterations=2, batch_size=2, learning_rate=1e-3,
            regularization=0.01, beta_start=20.0, beta_end=2.0, warmup_fraction=0.2,
            rounding_state=rounding, learn_activation_scales=True,
        )
        _enable_completed(restored, _units(restored))
        check_text(restored, original)
        self.assertEqual(len(rounding), 6)
        current = restored.state_dict()
        for name, record in rounding.items():
            weight, _, _ = combine_rounding([record] * 3)
            torch.testing.assert_close(weight, current[name], rtol=0, atol=0)
        changed_scales = []
        for name, module in restored.named_modules():
            if isinstance(module, AffineActivationQuantizer):
                if not torch.equal(module.scale, scales[name]):
                    changed_scales.append(name)
                self.assertFalse(module.qdrop_enabled)
        self.assertIn("visual.conv1.input_quantizer", changed_scales)
        self.assertTrue(any("resblocks.0." in name for name in changed_scales))
        self.assertIn("visual.projection_input_quantizer", changed_scales)
        _check_frozen_state(current, common, rounding)
        for key in ("visual.ln_pre.bias", next(iter(scales)) + ".zero_point",
                    "visual.conv1.weight_quantization_grid.scale"):
            corrupted = {**current, key: current[key] + 1}
            with self.assertRaisesRegex(ValueError, "frozen state changed"):
                _check_frozen_state(corrupted, common, rounding)

        data = torch.randn(12, 3, 4, 4)

        class Dataset:
            root, classes = "/valid", ["a", "b"]
            samples = [(f"/valid/{index}.png", index % 2) for index in range(12)]

            def __len__(self):
                return len(data)

            def __getitem__(self, index):
                return data[index], index % 2

        dataset = Dataset()
        dataset.targets = [index % 2 for index in range(len(dataset))]
        manifests = [
            sample_manifest(dataset, list(range(seed * 4, seed * 4 + 4)), seed, "member optimization")
            for seed in range(3)
        ]
        config = {"tiny_synthetic_test": True}
        args = parser().parse_args(["--iterations", "2", "--batch_size", "2",
                                    "--calibration_batch_size", "4", "--workers", "0"])
        with tempfile.TemporaryDirectory() as directory, patch(
            "clip.tokenize", return_value=tokens
        ), redirect_stdout(StringIO()):
            args.save_root = Path(directory) / "resumed"
            with patch("quant.bagging_rounding.time.monotonic", side_effect=[0, 0, 1, 100]), patch(
                "torch.optim.Adam", wraps=torch.optim.Adam
            ) as adam, patch(
                "torch.optim.lr_scheduler.CosineAnnealingLR",
                wraps=torch.optim.lr_scheduler.CosineAnnealingLR,
            ) as scheduler:
                completed = train_member(
                    original, common, grids, dataset, manifests[0], config, args, 50, device="cpu"
                )
            self.assertFalse(completed)
            self.assertEqual([call.kwargs["lr"] for call in adam.call_args_list], [1e-3, 4e-5])
            self.assertEqual(scheduler.call_args.kwargs, {"T_max": 2, "eta_min": 0.0})
            checkpoint = args.save_root / "member1/checkpoint.pt"
            self.assertEqual(load_member(checkpoint)["completed"], ["visual.conv1"])
            self.assertTrue(train_member(
                original, common, grids, dataset, manifests[0], config, args, float("inf"), device="cpu"
            ))
            resumed = load_member(checkpoint)
            self.assertTrue(checkpoint.with_name("rounding.pt").is_file())
            self.assertNotIn("rounding", torch.load(checkpoint, weights_only=False))
            checkpoint.with_name("metadata.json").unlink()
            with patch("quant.bagging_rounding._reconstruct_block", side_effect=AssertionError("retrained")):
                self.assertTrue(train_member(
                    original, common, grids, dataset, manifests[0], config, args, float("inf"), device="cpu"
                ))
            self.assertEqual(json.loads(checkpoint.with_name("metadata.json").read_text())["status"], "complete")
            args.save_root = Path(directory) / "uninterrupted"
            train_member(
                original, common, grids, dataset, manifests[0], config, args, float("inf"), device="cpu"
            )
            uninterrupted = load_member(args.save_root / "member1/checkpoint.pt")
            for key, value in resumed["state_dict"].items():
                torch.testing.assert_close(value, uninterrupted["state_dict"][key], rtol=0, atol=0)
            for name, record in resumed["rounding"].items():
                for key in ("hard_u", "soft_h", "floor", "scale", "zero_point"):
                    torch.testing.assert_close(record[key], uninterrupted["rounding"][name][key], rtol=0, atol=0)
            args.save_root = Path(directory) / "resumed"
            for manifest in manifests[1:]:
                train_member(
                    original, common, grids, dataset, manifest, config, args, float("inf"), device="cpu"
                )
            models, soup = merge_members(common, original, config, args)
            self.assertEqual(len(models), 3)
            self.assertTrue(torch.isfinite(soup.encode_image(data[:2])).all())
            self.assertTrue((args.save_root / "soup.pt").is_file())
            diagnostics = json.loads((args.save_root / "diagnostics.json").read_text())
            self.assertEqual(len(diagnostics["weights"]), 6)
            positive_std = False
            for name in scales:
                scale_key, zero_key = name + ".scale", name + ".zero_point"
                scale, zero, report = combine_activation(
                    [model.state_dict()[scale_key] for model in models],
                    [model.state_dict()[zero_key] for model in models],
                )
                torch.testing.assert_close(soup.state_dict()[scale_key], scale, rtol=0, atol=0)
                torch.testing.assert_close(soup.state_dict()[zero_key], zero, rtol=0, atol=0)
                self.assertEqual(diagnostics["activations"][name], report)
                positive_std |= report["relative_std_max"] > 0
            self.assertTrue(positive_std)
            with patch("quant.bagging_rounding.evaluation_datasets", return_value=[
                (name, dataset, dataset.classes) for name in ("CINIC-10 test", "Imagenette val", "STL-10 test")
            ]):
                rows = evaluate(original, models, soup, None, args, device="cpu")
            self.assertEqual(len(rows), 18)
            for row in rows:
                self.assertEqual(row["inference_cost"], 3 if row["model"] == "output ensemble" else 1)
                self.assertTrue(0 <= row["top1_percent"] <= 100)
                self.assertTrue(-1.00001 <= row["cosine"] <= 1.00001)
            order = torch.load(args.save_root / "cinic-10_evaluation_order.pt", weights_only=True)
            expected = torch.randperm(12, generator=torch.Generator().manual_seed(args.sample_seed))
            self.assertTrue(torch.equal(order["ids"], expected))
            summary = next(row for row in rows if row["model"] == "member mean +/- std")
            members_top1 = torch.tensor([row["top1_percent"] for row in rows
                                        if row["dataset"] == summary["dataset"]
                                        and row["model"] in ("member1", "member2", "member3")],
                                       dtype=torch.float64)
            self.assertAlmostEqual(summary["top1_percent"], members_top1.mean().item())
            self.assertAlmostEqual(summary["top1_percent_std"], members_top1.std(correction=0).item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
