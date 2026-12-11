"""Jetson Nano: CIFAR-10 zero-shot inference with the final CORP -> LS-ViT (image W3A3) CLIP ViT-B/32 + QuAR-late.

Same task as dummy/nano_test_only_clip.py (pick a random image, predict one of the 10 CIFAR-10 classes), but the
image encoder is our final compressed model and the 17 late activation sites are corrected with QuAR using the
test statistics saved in models/quar_statics.

Self-contained on purpose: the Nano needs only torch, numpy and Pillow (no torchvision, no clip/ or quant/ package,
no pickled nn.Module). Every file it reads is produced by tools/export_nano_corp2ls_quar.py:

    Nano_Project/
      final_nano_inference_corp2ls_quar.py   (this file)
      model/corp2ls_w3a3_quar.npz            (W3 weight codes + grids, activation grids, QuAR statistics, text features)
      model/manifest.json                    (shapes, bits, QuAR settings, provenance)
      inference_images/<class>_<index>.png   (30 clean CIFAR-10 test images, 3 per class)
      jetson_run_log.txt                     (written by this script: everything printed, appended per run)

Arithmetic mirrors quant/activation_quant.py (AffineActivationQuantizer, CLIPQuantizedAttention, ActivationQuantized*)
and quant/quar.py (QuARAdapter._correct); the export script checks this file against them before writing.
Python 3.6 / older PyTorch compatible (no walrus, no math.prod, no torch.inference_mode).
"""
import argparse
import datetime
import json
import os
import random
import re
import shlex
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = HERE / "model"
DEFAULT_IMAGE_DIR = HERE / "inference_images"
DEFAULT_LOG_FILE = HERE / "jetson_run_log.txt"  # Jetson Nano run evidence (Final Project slide 15)
WEIGHTS_FILE = "corp2ls_w3a3_quar.npz"
MANIFEST_FILE = "manifest.json"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


# ---------------------------------------------------------------- preprocessing (= clip.clip._transform, no torchvision)
def preprocess(image, size):
    """Resize(size, bicubic) -> CenterCrop(size) -> RGB -> ToTensor -> Normalize, same order as CLIP's _transform."""
    width, height = image.size
    short, long = (width, height) if width <= height else (height, width)
    new_short, new_long = size, int(size * long / short)
    new_w, new_h = (new_short, new_long) if width <= height else (new_long, new_short)
    if (new_w, new_h) != (width, height):
        image = image.resize((new_w, new_h), BICUBIC)
    top = int(round((new_h - size) / 2.0))
    left = int(round((new_w - size) / 2.0))
    image = image.crop((left, top, left + size, top + size)).convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div(255.0)
    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(CLIP_STD).view(3, 1, 1)
    return (tensor - mean) / std


# ---------------------------------------------------------------- QuAR-late (= quant/quar.py QuARAdapter, kind='w3a3')
class NanoQuAR:
    """Channel correction x' = (1-lam) x + lam (a (x - mu_t) + mu_s), a = clamp(std_s / (std_t + eps), 1/clip, clip).

    mode 'frozen': mu_t / std_t are the saved test statistics (models/quar_statics), never updated (default; one image per
                   forward, so a per-batch std of the global CLS site would be degenerate).
    mode 'online': exact QuARAdapter semantics starting from the saved test statistics (local sites: correct with the
                   pre-update moments then update; global site: update first, then correct).
    mode 'off'   : no correction (plain W3A3).
    """

    def __init__(self, arrays, manifest, device, mode):
        if mode not in ("frozen", "online", "off"):
            raise ValueError("QuAR mode must be frozen, online or off")
        quar = manifest["quar"]
        self.mode, self.device = mode, device
        self.eps, self.clamp_max = float(quar["eps"]), float(quar["clip"])
        self.clamp_min = 1.0 / self.clamp_max
        self.estimator, self.ema_alpha = quar["estimator"], quar["ema_alpha"]
        self.sites = {}
        for name in quar["sites"]:
            meta = quar["state"][name]

            def load(key, name=name):
                return torch.from_numpy(arrays["quar/{}/{}".format(name, key)]).to(device=device, dtype=torch.float64)

            site = {"type": meta["type"], "lam": float(quar["lambdas"][name]), "bc": int(meta["bc"]),
                    "src_mean": load("src_mean"), "src_std": load("src_std")}
            if meta["type"] == "global":
                site["mu"], site["sig"] = load("mu_t"), load("sigma_t")
            else:
                site["m"], site["q"] = load("m"), load("q")
            self.sites[name] = site
        self.frozen = {name: self._coefficients(name) for name in self.sites}

    def _statistics(self, site):
        if site["type"] == "global":
            return site["mu"], site["sig"]
        return site["m"], (site["q"] - site["m"] * site["m"]).clamp(min=self.eps).sqrt()

    def _coefficients(self, name):
        site = self.sites[name]
        mu_t, std_t = self._statistics(site)
        numerator, denominator = site["src_std"], std_t + self.eps
        if not (bool(torch.isfinite(numerator).all()) and bool(torch.isfinite(denominator).all())
                and bool((numerator > 0).all()) and bool((denominator > 0).all())):
            raise ValueError("{}: QuAR ratio needs finite positive statistics".format(name))
        a = (numerator / denominator).clamp(self.clamp_min, self.clamp_max)
        return a.float(), mu_t.float(), site["src_mean"].float()

    def _alpha(self, bc):
        return 1.0 / (bc + 1) if self.estimator == "cumulative" else float(self.ema_alpha)

    def __call__(self, name, values):
        if self.mode == "off" or name not in self.sites:
            return values
        site = self.sites[name]
        if self.mode == "online":
            flat = values.detach().double().reshape(-1, values.shape[-1])
            alpha = self._alpha(site["bc"])
            if site["type"] == "global":  # inclusive: update, then correct
                site["mu"] = (1 - alpha) * site["mu"] + alpha * flat.mean(0)
                site["sig"] = (1 - alpha) * site["sig"] + alpha * flat.std(0, unbiased=False)
                site["bc"] += 1
                a, mu_t, mu_s = self._coefficients(name)
            else:  # lag: correct with the pre-update moments, then update
                a, mu_t, mu_s = self._coefficients(name)
                site["m"] = (1 - alpha) * site["m"] + alpha * flat.mean(0)
                site["q"] = (1 - alpha) * site["q"] + alpha * (flat * flat).mean(0)
                site["bc"] += 1
        else:
            a, mu_t, mu_s = self.frozen[name]
        lam = site["lam"]
        return ((1 - lam) * values + lam * (a * (values - mu_t) + mu_s)).to(values.dtype)


# ---------------------------------------------------------------- final image encoder (CORP-pruned MLP, W3A3 fake quant)
class FinalImageEncoder(object):
    """CLIP ViT-B/32 visual tower in batch-first layout. Activation quantizers follow AffineActivationQuantizer.forward;
    weights are reconstructed once from the saved 3-bit codes ((code - zero) * scale), exactly as WeightQuantizationGrid."""

    def __init__(self, arrays, manifest, device, quar):
        self.device, self.quar = device, quar
        self.heads, self.layers = int(manifest["heads"]), int(manifest["layers"])
        self.patch = int(manifest["patch_size"])
        self.ln_eps = float(manifest["layernorm_eps"])
        self.p = {}
        for name in manifest["float_parameters"]:
            self.p[name] = torch.from_numpy(arrays["param/" + name]).to(device)
        for name, spec in manifest["weight_grids"].items():
            codes = torch.from_numpy(arrays["w3/{}/codes".format(name)].astype(np.float64 if spec["dtype"] == "float64" else np.float32))
            scale = torch.from_numpy(arrays["w3/{}/scale".format(name)])
            zero = torch.from_numpy(arrays["w3/{}/zero".format(name)])
            self.p[name] = ((codes - zero) * scale).to(torch.float32).reshape(spec["shape"]).to(device)
        self.aq = {}
        for name, spec in manifest["activation_quantizers"].items():
            scale = torch.from_numpy(arrays["aq/{}/scale".format(name)]).to(device=device, dtype=torch.float32)
            zero = torch.from_numpy(arrays["aq/{}/zero".format(name)]).to(device=device, dtype=torch.float32).round()
            self.aq[name] = (scale, zero, float((1 << int(spec["bits"])) - 1))

    def fq(self, name, values):
        """QuAR correction (only at its 17 sites) and then the A3/A8 fake quantizer of `name`."""
        values = self.quar(name, values)
        scale, zero, qmax = self.aq[name]
        codes = ((values.float() / scale).round() + zero).clamp(0, qmax)
        return ((codes - zero) * scale).to(values.dtype)

    def layer_norm(self, x, prefix):
        return F.layer_norm(x.float(), (x.shape[-1],), self.p[prefix + ".weight"], self.p[prefix + ".bias"], self.ln_eps)

    def block(self, x, index):
        """x: sequence-first [L, B, C]. Same tensor layouts (and transposed views) as the training code, so the matmuls
        see identical memory layouts: a 1e-6 float difference can flip a 3-bit rounding and grow through later blocks."""
        pre = "visual.transformer.resblocks.{}".format(index)
        length, batch, width = x.shape
        head_dim = width // self.heads
        # attention (CLIPQuantizedAttention.forward)
        h = self.fq(pre + ".attn.qkv_input_quantizer", self.layer_norm(x, pre + ".ln_1").transpose(0, 1))
        qkv = F.linear(h, self.p[pre + ".attn.in_proj_weight"], self.p[pre + ".attn.in_proj_bias"])
        qkv = qkv.reshape(batch, length, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.fq(pre + ".attn.query_quantizer", q)
        k = self.fq(pre + ".attn.key_quantizer", k.transpose(-2, -1))
        probability = F.softmax(torch.matmul(q, k) * (head_dim ** -0.5), dim=-1)
        probability = self.fq(pre + ".attn.probability_quantizer", probability)
        v = self.fq(pre + ".attn.value_quantizer", v)
        h = torch.matmul(probability, v).transpose(1, 2).reshape(batch, length, width)
        h = self.fq(pre + ".attn.projection_input_quantizer", h)
        h = F.linear(h, self.p[pre + ".attn.out_proj.weight"], self.p[pre + ".attn.out_proj.bias"])
        x = x + h.transpose(0, 1)
        # MLP (CORP-pruned hidden width; ActivationQuantizedLinear with sequence_first=True)
        h = self.fq(pre + ".mlp.c_fc.input_quantizer", self.layer_norm(x, pre + ".ln_2").transpose(0, 1)).transpose(0, 1)
        h = F.linear(h, self.p[pre + ".mlp.c_fc.weight"], self.p[pre + ".mlp.c_fc.bias"])
        h = h * torch.sigmoid(1.702 * h)  # QuickGELU
        h = self.fq(pre + ".mlp.c_proj.input_quantizer", h.transpose(0, 1)).transpose(0, 1)
        return x + F.linear(h, self.p[pre + ".mlp.c_proj.weight"], self.p[pre + ".mlp.c_proj.bias"])

    def __call__(self, images):
        x = self.fq("visual.conv1.input_quantizer", images.to(self.device, torch.float32))  # A8 patch input
        x = F.conv2d(x, self.p["visual.conv1.weight"], None, stride=self.patch)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.p["visual.class_embedding"] + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + self.p["visual.positional_embedding"]
        x = self.layer_norm(x, "visual.ln_pre").permute(1, 0, 2)  # NLD -> LND
        for index in range(self.layers):
            x = self.block(x, index)
        x = self.layer_norm(x.permute(1, 0, 2)[:, 0, :], "visual.ln_post")
        x = self.fq("visual.projection_input_quantizer", x)  # QuAR global site
        return x @ self.p["visual.proj"]


def load_final_model(model_dir, device, quar_mode):
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    with np.load(str(model_dir / WEIGHTS_FILE), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    quar = NanoQuAR(arrays, manifest, device, quar_mode)
    encoder = FinalImageEncoder(arrays, manifest, device, quar)
    text = torch.from_numpy(arrays["text/features"]).to(device=device, dtype=torch.float32)
    return encoder, text, manifest


# ---------------------------------------------------------------- CLI
def image_paths(path):
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Unsupported image file: {}".format(path))
        return [path]
    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError("No supported images in directory: {}".format(path))
        return images
    raise ValueError("Image file or directory does not exist: {}".format(path))


def filename_label(path, classes):
    match = re.fullmatch(r"([a-z]+)_\d+", path.stem.lower())
    return match.group(1) if match and match.group(1) in classes else None


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


class _Tee(object):
    """Write to the console and the run log at the same time (flushed per write so a crash keeps the log)."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return self.stream.isatty()


def main():
    parser = argparse.ArgumentParser(description="Final CORP -> LS-ViT W3A3 + QuAR CLIP: CIFAR-10 zero-shot inference")
    parser.add_argument("--image", default=str(DEFAULT_IMAGE_DIR),
                        help="image file, or a directory to sample from (default: inference_images/)")
    parser.add_argument("--count", type=int, default=1, help="random images to classify from a directory (default 1)")
    parser.add_argument("--all", action="store_true", help="classify every image in the directory in sorted order")
    parser.add_argument("--seed", type=int, default=None, help="random seed for picking images (default: unseeded)")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--quar", choices=("frozen", "online", "off"), default="frozen",
                        help="QuAR with the saved test statistics (frozen, default), updated per image (online), or disabled")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--warmup", type=int, default=2, help="untimed warm-up forwards before timing (default 2)")
    parser.add_argument("--log", default=str(DEFAULT_LOG_FILE),
                        help="run log that receives everything printed, appended per run "
                             "(default: jetson_run_log.txt next to this script; '' disables)")
    args = parser.parse_args()
    if not args.log:
        run(args)
        return
    log_path = Path(args.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(log_path), "a", encoding="utf-8") as log:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(stdout, log), _Tee(stderr, log)
        try:
            print("=" * 100, flush=True)
            print("Run started: {} | log file: {}".format(
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), log_path), flush=True)
            run(args)
            print("Run finished: {} | status: OK".format(
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        except BaseException as error:
            if isinstance(error, SystemExit) and not error.code:
                raise
            traceback.print_exc()  # goes to the console and the log once
            print("Run finished: {} | status: FAILED".format(
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")), flush=True)
            raise SystemExit(1)
        finally:
            sys.stdout, sys.stderr = stdout, stderr


def run(args):

    original_argv = getattr(sys, "orig_argv", None)
    command = original_argv if original_argv else [sys.executable] + sys.argv
    print("Working directory:", os.getcwd(), flush=True)
    print("Python executable:", sys.executable, "| Python", sys.version.split()[0], "| torch", torch.__version__, flush=True)
    print("Command:", " ".join(shlex.quote(arg) for arg in command), flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu only if CPU inference is intended.")
        print("Device: cuda ({})".format(torch.cuda.get_device_name(torch.cuda.current_device())), flush=True)
        torch.zeros(1, device="cuda")
        synchronize(args.device)
        # always off: workaround for 'Unable to find a valid cuDNN algorithm' on Jetson;
        # set only after CUDA is initialised (setting it earlier aborted on Jetson torch 1.8)
        torch.backends.cudnn.enabled = False
        print("cuDNN: disabled", flush=True)
    else:
        print("Device: cpu", flush=True)

    start = time.perf_counter()
    encoder, text_features, manifest = load_final_model(args.model_dir, args.device, args.quar)
    classes = tuple(manifest["classes"])
    print("Model: {} | compressed model file: {} | load {:.1f}s".format(
        manifest["model"], Path(args.model_dir).resolve() / WEIGHTS_FILE, time.perf_counter() - start), flush=True)
    print("  image encoder: W{}A{} (patch input A8), image MLP hidden per block {}".format(
        manifest["weight_bits"], manifest["activation_bits"], manifest["mlp_hidden"]), flush=True)
    print("  QuAR: mode={} | statistics {} / segment '{}' (bc={}) | {} sites".format(
        args.quar, manifest["quar"]["statics_file"], manifest["quar"]["segment"],
        manifest["quar"]["segment_bc"], len(manifest["quar"]["sites"])), flush=True)
    print("  text features: {} prompts '{}' from the FP32 text encoder (precomputed)".format(
        len(classes), manifest["prompt_template"]), flush=True)

    paths = image_paths(Path(args.image))
    if Path(args.image).is_dir() and not args.all:
        if not 1 <= args.count <= len(paths):
            raise ValueError("--count must be in [1, {}]".format(len(paths)))
        paths = random.Random(args.seed).sample(paths, args.count)

    size = int(manifest["input_resolution"])
    logit_scale = float(manifest["logit_scale"])
    with torch.no_grad():
        if args.warmup > 0:
            dummy = torch.zeros(1, 3, size, size, device=args.device)
            saved_mode, encoder.quar.mode = encoder.quar.mode, ("off" if args.quar == "online" else encoder.quar.mode)
            for _ in range(args.warmup):  # warm-up must not advance the online QuAR state
                encoder(dummy)
            encoder.quar.mode = saved_mode
            synchronize(args.device)
        correct, timings = 0, []
        for path in paths:
            try:
                with Image.open(str(path)) as image:
                    image_tensor = preprocess(image, size).unsqueeze(0)
            except (OSError, ValueError) as error:
                raise ValueError("Could not read image {}: {}".format(path, error))
            synchronize(args.device)
            begin = time.perf_counter()
            image_features = encoder(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            probabilities = (logit_scale * image_features @ text_features.t()).softmax(dim=-1)
            score, index = probabilities[0].max(dim=-1)
            synchronize(args.device)
            elapsed = (time.perf_counter() - begin) * 1000
            timings.append(elapsed)
            label = filename_label(path, classes)
            predicted = classes[index.item()]
            correct += int(label == predicted)
            print("Input: {} | Prediction: {} ({:.2%}) | filename label: {} | {:.1f} ms".format(
                path, predicted, score.item(), label or "unknown", elapsed), flush=True)
    if len(paths) > 1:
        labelled = sum(filename_label(p, classes) is not None for p in paths)
        print("Summary: {} images | top-1 {}/{} | latency mean {:.1f} ms, median {:.1f} ms".format(
            len(paths), correct, labelled, float(np.mean(timings)), float(np.median(timings))), flush=True)


if __name__ == "__main__":
    main()
