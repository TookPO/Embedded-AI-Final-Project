"""Build Nano_Project/ for final_nano_inference_corp2ls_quar.py (run on the PC / Colab with this repository, not on the Nano).

    python -m tools.export_nano_corp2ls_quar                      # defaults below, writes ./Nano_Project
    python -m tools.export_nano_corp2ls_quar --out /path/Nano_Project --device cuda

Reads
  models/Corp_then_LS_Vit_only_img/stage_2.pt (+ stage_2.json)   final CORP (image MLP 20%) -> LS-ViT (image W3A3, text FP32)
  models/quar_statics/<file>.pt                                   QuAR source + test statistics written by the 4.7 notebook
  data/CIFAR-10/cifar-10-batches-py/test_batch                    clean CIFAR-10 test images for inference_images/
Writes (Nano_Project/)
  final_nano_inference_corp2ls_quar.py, model/corp2ls_w3a3_quar.npz, model/manifest.json, inference_images/*.png

The stage file is a pickled nn.Module saved by PyTorch 2.x / Python 3.13 and needs this repository's classes, so it is
converted to plain numpy arrays: 3-bit weight codes (uint8) + per-channel grids, activation grids, QuAR statistics and
the 10 CIFAR-10 text features from the (unquantized) FP32 text encoder. Before writing, the Nano encoder is checked
against the original model (QuAR off) and against quant.quar.QuARAdapter (QuAR online) on the exported images.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import pickle
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import clip  # noqa: E402
from clip.clip import _transform  # noqa: E402
from caching.combination_runner import CIFAR10_CLASSES, _completed_stage  # noqa: E402
from quant.activation_quant import (  # noqa: E402
    AffineActivationQuantizer, WeightQuantizationGrid,
    verify_clip_activation_quantization, verify_clip_weight_quantization,
)
from quant.quar import LATE_GLOBAL_Q, LATE_Q, GlobalMeanStd, QuARAdapter, StreamMoments  # noqa: E402

NANO_SCRIPT = "final_nano_inference_corp2ls_quar.py"
WEIGHTS_FILE = "corp2ls_w3a3_quar.npz"
MANIFEST_FILE = "manifest.json"
PROMPT = "a photo of a {}"
DEFAULT_STATICS = "models/quar_statics/CORP+LS-ViT__s47__cumulative__20261209-135825.pt"


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid_weights(model):
    """{name: (weight tensor, WeightQuantizationGrid)} for the 50 image W3 weights (same list as verify_clip_weight_quantization)."""
    visual = model.visual
    entries = {"visual.conv1.weight": (visual.conv1, "weight"), "visual.proj": (visual, "proj")}
    for index, block in enumerate(visual.transformer.resblocks):
        name = "visual.transformer.resblocks.{}".format(index)
        entries[name + ".attn.in_proj_weight"] = (block.attn, "in_proj_weight")
        entries[name + ".attn.out_proj.weight"] = (block.attn.out_proj, "weight")
        entries[name + ".mlp.c_fc.weight"] = (block.mlp.c_fc, "weight")
        entries[name + ".mlp.c_proj.weight"] = (block.mlp.c_proj, "weight")
    result = {}
    for name, (owner, attribute) in entries.items():
        grid = getattr(owner, attribute + "_quantization_grid")
        expect(isinstance(grid, WeightQuantizationGrid), "{}: missing weight grid".format(name))
        result[name] = (getattr(owner, attribute).detach().cpu(), grid)
    return result


def export_model(model, statics, segment, model_sha):
    arrays, manifest = {}, {}
    # ---- W3 weights: uint8 codes + grids; reconstruction must be bit-exact ----
    weight_specs = {}
    for name, (weight, grid) in grid_weights(model).items():
        codes = (weight.to(grid.scale.dtype) / grid.scale.cpu()).round() + grid.zero_point.cpu()
        expect(bool(((codes >= 0) & (codes <= (1 << grid.bits) - 1)).all()), "{}: codes outside the grid".format(name))
        rebuilt = ((codes - grid.zero_point.cpu()) * grid.scale.cpu()).to(torch.float32)
        expect(torch.equal(rebuilt, weight.float()), "{}: (code - zero) * scale does not reproduce the weight".format(name))
        arrays["w3/{}/codes".format(name)] = codes.numpy().astype(np.uint8)
        arrays["w3/{}/scale".format(name)] = grid.scale.cpu().numpy()
        arrays["w3/{}/zero".format(name)] = grid.zero_point.cpu().numpy()
        weight_specs[name] = {"shape": list(weight.shape), "bits": grid.bits, "dtype": str(grid.scale.dtype).replace("torch.", "")}
    # ---- activation quantizers ----
    activation_specs = {}
    for short, module in model.visual.named_modules():
        if isinstance(module, AffineActivationQuantizer):
            name = "visual." + short
            expect(module.enabled and not module.qdrop_enabled, "{}: quantizer must be enabled with QDrop off".format(name))
            arrays["aq/{}/scale".format(name)] = module.scale.detach().cpu().float().numpy()
            arrays["aq/{}/zero".format(name)] = module.zero_point.detach().cpu().float().numpy()
            activation_specs[name] = {"bits": module.bits, "shape": list(module.scale.shape)}
    expect(len(activation_specs) == 2 + 8 * len(model.visual.transformer.resblocks), "unexpected number of image activation quantizers")
    # ---- remaining float parameters (LayerNorms, biases, embeddings) ----
    float_names = []
    for key, value in model.visual.state_dict().items():
        name = "visual." + key
        if name in weight_specs or "_quantization_grid." in key or "quantizer." in key:
            continue
        arrays["param/" + name] = value.detach().cpu().float().numpy()
        float_names.append(name)
    # ---- text features (FP32 text encoder of the final model; same prompts as the notebooks) ----
    expect(not any(isinstance(m, AffineActivationQuantizer) for m in model.transformer.modules()), "text encoder must be FP32")
    device = next(model.parameters()).device
    with torch.no_grad():
        tokens = clip.tokenize([PROMPT.format(c) for c in CIFAR10_CLASSES]).to(device)
        text = F.normalize(model.encode_text(tokens).float(), dim=-1)
    arrays["text/features"] = text.cpu().numpy()
    # ---- QuAR: source statistics + test statistics of the chosen segment ----
    meta = statics["metadata"]
    expect(meta["kind"] == "w3a3" and meta["checkpoint_sha256"] == model_sha,
           "QuAR statics were computed for checkpoint {}, not {}".format(meta["checkpoint_sha256"], model_sha))
    expect(segment in statics["segments"], "segment {!r} not in {}".format(segment, sorted(statics["segments"])))
    source = statics["sources"][meta["source"]["segment_source_experiment"].get(segment, meta["experiment"])]
    test = statics["segments"][segment]["test"]
    expect(list(meta["quar"]["sites"]) == list(LATE_Q) and set(test) == set(LATE_Q), "QuAR sites differ from quant.quar.LATE_Q")
    state = {}
    for name in LATE_Q:
        arrays["quar/{}/src_mean".format(name)] = source[name]["ch_mean"].double().numpy()
        arrays["quar/{}/src_std".format(name)] = source[name]["ch_std"].double().numpy()
        entry = test[name]
        expect(entry["type"] == ("global" if name == LATE_GLOBAL_Q else "local"), "{}: unexpected stream type".format(name))
        keys = ("mu_t", "sigma_t") if entry["type"] == "global" else ("m", "q")
        for key in keys:
            arrays["quar/{}/{}".format(name, key)] = entry[key].double().numpy()
        state[name] = {"type": entry["type"], "bc": int(entry["bc"]), "n_channels": int(source[name]["n_channels"])}
    visual = model.visual
    manifest.update({
        "model": "CORP+LS-ViT (CLIP ViT-B/32, image MLP CORP 20%, image W3A3 LS-ViT, text FP32)",
        "checkpoint_sha256": model_sha,
        "classes": list(CIFAR10_CLASSES), "prompt_template": PROMPT, "logit_scale": float(model.logit_scale.exp().item()),
        "input_resolution": int(visual.input_resolution), "patch_size": int(visual.conv1.kernel_size[0]),
        "layers": len(visual.transformer.resblocks), "heads": int(visual.transformer.resblocks[0].attn.num_heads),
        "layernorm_eps": float(visual.ln_pre.eps), "weight_bits": 3, "activation_bits": 3,
        "mlp_hidden": [int(b.mlp.c_fc.out_features) for b in visual.transformer.resblocks],
        "weight_grids": weight_specs, "activation_quantizers": activation_specs, "float_parameters": float_names,
        "quar": {"statics_file": None, "segment": segment, "segment_bc": int(test[LATE_Q[0]]["bc"]),
                 "estimator": meta["estimator"], "ema_alpha": meta["quar"]["ema_alpha"], "lambdas": meta["quar"]["lambdas"],
                 "clip": meta["quar"]["clip"], "eps": meta["quar"]["eps"], "sites": list(LATE_Q), "state": state,
                 "source_dataset": meta["source"]["dataset"], "source_images": meta["source"]["images"]},
    })
    return arrays, manifest, text


def export_images(cifar10_root, excluded, per_class, seed, out_dir):
    """`per_class` clean CIFAR-10 test images per class, never one of the QuAR test-statistic images."""
    with open(Path(cifar10_root) / "cifar-10-batches-py" / "test_batch", "rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = batch["labels"]
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = []
    for label, name in enumerate(CIFAR10_CLASSES):
        pool = [i for i, y in enumerate(labels) if y == label and i not in excluded]
        for index in sorted(rng.sample(pool, per_class)):
            path = out_dir / "{}_{:05d}.png".format(name, index)
            Image.fromarray(images[index]).save(path)
            chosen.append((path, label))
    return chosen


def load_nano_module(path):
    spec = importlib.util.spec_from_file_location("nano_inference", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_adapter_state(adapter, statics, segment):
    for name, entry in statics["segments"][segment]["test"].items():
        stream = adapter.streams[name]
        if entry["type"] == "global":
            expect(isinstance(stream, GlobalMeanStd), name)
            stream.mu, stream.sig = entry["mu_t"].double().clone(), entry["sigma_t"].double().clone()
        else:
            expect(isinstance(stream, StreamMoments), name)
            stream.m, stream.q = entry["m"].double().clone(), entry["q"].double().clone()
        stream.bc = int(entry["bc"])


def validate(nano, out_dir, model, statics, segment, chosen, device, text):
    """Nano encoder vs the original model (QuAR off) and vs QuARAdapter (QuAR online, saved test state); preprocessing too."""
    reference_transform = _transform(model.visual.input_resolution)
    probe = Image.open(str(chosen[0][0])).resize((47, 31))  # non-square probe for the resize/crop arithmetic
    for image in [Image.open(str(p)) for p, _ in chosen] + [probe]:
        expect(torch.allclose(nano.preprocess(image, 224), reference_transform(image), atol=1e-6), "preprocessing differs from CLIP _transform")
    batch = torch.stack([nano.preprocess(Image.open(str(p)), 224) for p, _ in chosen]).to(device)
    labels = torch.tensor([y for _, y in chosen])
    report = {}
    with torch.no_grad():
        encoder, nano_text, _ = nano.load_final_model(out_dir / "model", device, "off")
        expect(torch.allclose(nano_text, text, atol=0), "text features differ")
        plain_ref = F.normalize(model.encode_image(batch).float(), dim=-1)
        plain_nano = F.normalize(encoder(batch).float(), dim=-1)
        report["off"] = (plain_nano - plain_ref).abs().max().item()
        expect(report["off"] < 1e-3 and torch.equal((plain_nano @ text.t()).argmax(-1), (plain_ref @ text.t()).argmax(-1)),
               "QuAR off: Nano encoder differs from the stage model (max |diff| {:.2e})".format(report["off"]))
        source = statics["sources"][statics["metadata"]["source"]["segment_source_experiment"].get(segment, statics["metadata"]["experiment"])]
        adapter = QuARAdapter(model, source, kind="w3a3", estimator=statics["metadata"]["estimator"])
        encoder_online, _, _ = nano.load_final_model(out_dir / "model", device, "online")
        diffs = []
        with adapter:
            set_adapter_state(adapter, statics, segment)
            for start in range(0, len(batch), 10):  # same batches, same running state on both sides
                ref = F.normalize(model.encode_image(batch[start:start + 10]).float(), dim=-1)
                new = F.normalize(encoder_online(batch[start:start + 10]).float(), dim=-1)
                diffs.append((new - ref).abs().max().item())
                expect(torch.equal((new @ text.t()).argmax(-1), (ref @ text.t()).argmax(-1)), "QuAR online: predictions differ")
        report["online"] = max(diffs)
        expect(report["online"] < 1e-3, "QuAR online: Nano differs from QuARAdapter (max |diff| {:.2e})".format(report["online"]))
        encoder_frozen, _, _ = nano.load_final_model(out_dir / "model", device, "frozen")
        frozen = F.normalize(encoder_frozen(batch).float(), dim=-1)
        for key, features in (("top1_off", plain_nano), ("top1_frozen", frozen)):
            report[key] = "{}/{}".format(int(((features @ text.t()).argmax(-1).cpu() == labels).sum()), len(labels))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="models/Corp_then_LS_Vit_only_img/stage_2.pt")
    parser.add_argument("--statics", default=DEFAULT_STATICS, help="models/quar_statics/*.pt written by the 4.7 notebook")
    parser.add_argument("--segment", default="clean", help="test-statistics segment used on the Nano (default: CIFAR-10 clean)")
    parser.add_argument("--cifar10-root", default="data/CIFAR-10")
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="Nano_Project")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nano-script", default=str(REPO_ROOT / NANO_SCRIPT), help="Nano inference script to copy and check")
    args = parser.parse_args()

    checkpoint, out_dir = Path(args.checkpoint), Path(args.out)
    nano_source = Path(args.nano_script)
    expect(nano_source.is_file(), "missing {}".format(nano_source))
    ast.parse(nano_source.read_text(encoding="utf-8"), feature_version=(3, 6))  # Nano (JetPack 4.x) ships Python 3.6
    expect(not out_dir.exists() or not any(out_dir.iterdir()), "{} exists and is not empty".format(out_dir))

    completed = _completed_stage(checkpoint, checkpoint.with_suffix(".json"), {}, "cpu")  # checks SHA-256 vs metadata
    expect(completed is not None, "{} is not a complete stage".format(checkpoint))
    model, _, model_sha = completed
    model = model.float().eval().to(args.device)
    verify_clip_weight_quantization(model, 3, quantize_image=True, quantize_text=False)
    verify_clip_activation_quantization(model, 3, quantize_image=True, quantize_text=False)
    statics = torch.load(args.statics, map_location="cpu", weights_only=False)

    arrays, manifest, text = export_model(model, statics, args.segment, model_sha)
    manifest["quar"]["statics_file"] = Path(args.statics).name
    excluded = set(random.Random(42).sample(range(10000), 5000))  # the 4.7 CIFAR-10 indices behind the saved test statistics
    (out_dir / "model").mkdir(parents=True, exist_ok=True)
    np.savez(str(out_dir / "model" / WEIGHTS_FILE), **arrays)
    (out_dir / "model" / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(str(nano_source), str(out_dir / NANO_SCRIPT))
    chosen = export_images(args.cifar10_root, excluded, args.per_class, args.seed, out_dir / "inference_images")

    report = validate(load_nano_module(out_dir / NANO_SCRIPT), out_dir, model, statics, args.segment, chosen, args.device, text)
    size = (out_dir / "model" / WEIGHTS_FILE).stat().st_size / 2 ** 20
    print("Nano_Project written to {}".format(out_dir.resolve()))
    print("  model/{}: {:.1f} MiB (sha256 {})".format(WEIGHTS_FILE, size, sha256(out_dir / "model" / WEIGHTS_FILE)[:16]))
    print("  QuAR statistics: {} / segment '{}'".format(manifest["quar"]["statics_file"], args.segment))
    print("  inference_images/: {} images ({} per class, outside the QuAR test-statistic indices)".format(len(chosen), args.per_class))
    print("  check vs stage model (QuAR off): max |Δembedding| {:.2e}; vs QuARAdapter (online): {:.2e}".format(report["off"], report["online"]))
    print("  top-1 on the exported images: QuAR off {}, QuAR frozen {}".format(report["top1_off"], report["top1_frozen"]))


if __name__ == "__main__":
    main()
