"""CLIP zero-shot inference with latency / memory / accuracy measurement.

Based on inference_test.py. Same CLIP model, prompts and image loading, plus:
  - model load time, parameter count and weight size
  - memory at each stage (system used, process RSS, PyTorch CUDA allocator)
  - text encoder / image encoder / end-to-end latency (warmup + repeat)
  - top-1 accuracy against the filename label
  - (optional) tegrastats log: GPU load, RAM, power, temperature

Python 3.6 compatible (Jetson Nano, JetPack 4.6).
"""
import argparse
import json
import os
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import clip
import torch
from PIL import Image

from inference_test import CLASSES, filename_label, image_paths


# ---------------------------------------------------------------- memory

def system_used_mb():
    """MemTotal - MemAvailable. On Jetson, CPU and GPU share this memory,
    so this is the most honest number for the whole footprint."""
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0])
        return (info["MemTotal"] - info["MemAvailable"]) / 1024.0
    except (OSError, KeyError, ValueError):
        return None


def swap_used_mb():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0])
        return (info["SwapTotal"] - info["SwapFree"]) / 1024.0
    except (OSError, KeyError, ValueError):
        return None


def process_rss_mb():
    """Current resident memory of this Python process (CPU side)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


def process_peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KB, macOS reports bytes
    return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0


def cuda_mb(device):
    """PyTorch caching allocator only. The CUDA context itself (hundreds of MB
    on Jetson) is NOT included here; compare with system_used_mb for that."""
    if device != "cuda":
        return None, None, None
    mb = 1024.0 * 1024.0
    return (torch.cuda.memory_allocated() / mb,
            torch.cuda.max_memory_allocated() / mb,
            torch.cuda.memory_reserved() / mb)


def reset_cuda_peak(device):
    if device != "cuda":
        return
    if hasattr(torch.cuda, "reset_peak_memory_stats"):
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.cuda.reset_max_memory_allocated()


class MemoryLog(object):
    def __init__(self, device):
        self.device = device
        self.rows = []
        self.base = None

    def snap(self, stage):
        used = system_used_mb()
        if self.base is None:
            self.base = used
        alloc, peak, reserved = cuda_mb(self.device)
        row = {
            "stage": stage,
            "system_used_mb": used,
            "system_delta_mb": None if used is None or self.base is None else used - self.base,
            "swap_used_mb": swap_used_mb(),
            "process_rss_mb": process_rss_mb(),
            "cuda_alloc_mb": alloc,
            "cuda_peak_mb": peak,
            "cuda_reserved_mb": reserved,
        }
        self.rows.append(row)
        return row

    def print_table(self):
        def fmt(v):
            return "-" if v is None else "{:.1f}".format(v)
        header = ("stage", "sys_used", "sys_delta", "swap", "proc_rss",
                  "cuda_alloc", "cuda_peak", "cuda_resv")
        keys = ("system_used_mb", "system_delta_mb", "swap_used_mb", "process_rss_mb",
                "cuda_alloc_mb", "cuda_peak_mb", "cuda_reserved_mb")
        print("\n[Memory, MB]")
        print("{:<24}".format(header[0]) + "".join("{:>11}".format(h) for h in header[1:]))
        for row in self.rows:
            print("{:<24}".format(row["stage"]) + "".join("{:>11}".format(fmt(row[k])) for k in keys))


# ---------------------------------------------------------------- timing

def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device, warmup, repeat):
    """Run fn `warmup` times (not measured), then `repeat` times. Returns ms list."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        sync(device)  # wait for GPU kernels, otherwise only launch time is measured
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def summarize(times):
    ordered = sorted(times)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    return {
        "n": len(times),
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p90_ms": p90,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
    }


def print_latency(name, stats):
    print("{:<26} mean {:8.2f} | median {:8.2f} | p90 {:8.2f} | min {:8.2f} | max {:8.2f} ms (n={})".format(
        name, stats["mean_ms"], stats["median_ms"], stats["p90_ms"],
        stats["min_ms"], stats["max_ms"], stats["n"]))


# ---------------------------------------------------------------- tegrastats

class Tegrastats(object):
    """Best-effort background tegrastats reader (Jetson only)."""
    RAM = re.compile(r"RAM (\d+)/(\d+)MB")
    GPU = re.compile(r"GR3D_FREQ (\d+)%")
    POWER = re.compile(r"(?:POM_5V_IN|VDD_IN) (\d+)(?:mW)?/(\d+)")
    TEMP = re.compile(r"(CPU|GPU)@([\d.]+)C")

    def __init__(self, interval_ms, log_path):
        self.interval_ms = interval_ms
        self.log_path = log_path
        self.proc = None
        self.thread = None
        self.samples = []

    def start(self):
        exe = shutil.which("tegrastats")
        if exe is None:
            print("tegrastats not found; skipping power/GPU-load logging", flush=True)
            return False
        self.proc = subprocess.Popen([exe, "--interval", str(self.interval_ms)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     universal_newlines=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return True

    def _read(self):
        with open(self.log_path, "w") as log:
            for line in self.proc.stdout:
                log.write(line)
                sample = {}
                m = self.RAM.search(line)
                if m:
                    sample["ram_mb"] = int(m.group(1))
                m = self.GPU.search(line)
                if m:
                    sample["gpu_load_pct"] = int(m.group(1))
                m = self.POWER.search(line)
                if m:
                    sample["power_in_mw"] = int(m.group(1))
                for unit, value in self.TEMP.findall(line):
                    sample["{}_temp_c".format(unit.lower())] = float(value)
                if sample:
                    self.samples.append(sample)

    def stop(self):
        if self.proc is None:
            return None
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.thread.join(timeout=3)
        summary = {}
        for key in ("ram_mb", "gpu_load_pct", "power_in_mw", "cpu_temp_c", "gpu_temp_c"):
            values = [s[key] for s in self.samples if key in s]
            if values:
                summary[key] = {"mean": statistics.mean(values), "max": max(values)}
        return summary


# ---------------------------------------------------------------- main

def count_params(module):
    return sum(p.numel() for p in module.parameters())


def weight_mb(module):
    return sum(p.numel() * p.element_size() for p in module.parameters()) / (1024.0 * 1024.0)


def main():
    parser = argparse.ArgumentParser(description="CLIP CIFAR-10 zero-shot inference + efficiency evaluation")
    parser.add_argument("--model", default="ViT-B/32", help="CLIP model name or checkpoint path")
    parser.add_argument("--image", required=True, help="Image file or directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--warmup", type=int, default=3, help="unmeasured runs before timing")
    parser.add_argument("--repeat", type=int, default=20, help="measured runs for encoder latency")
    parser.add_argument("--tegrastats", action="store_true", help="log GPU load/power/temp via tegrastats")
    parser.add_argument("--tegrastats-interval", type=int, default=200, help="tegrastats interval (ms)")
    parser.add_argument("--json", default=None, help="save all results to this JSON file")
    parser.add_argument("--no-cudnn", action="store_true",
                        help="disable cuDNN (workaround for 'Unable to find a valid cuDNN algorithm' on Jetson)")
    args = parser.parse_args()

    original_argv = getattr(sys, "orig_argv", None)
    command = original_argv if original_argv else [sys.executable] + sys.argv
    print("Working directory:", os.getcwd(), flush=True)
    print("Python executable:", sys.executable, flush=True)
    print("Command:", " ".join(shlex.quote(arg) for arg in command), flush=True)
    print("Requested model:", args.model, flush=True)
    print("torch:", torch.__version__, flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu only if CPU inference is intended.")
        print("Device: cuda ({})".format(torch.cuda.get_device_name(torch.cuda.current_device())), flush=True)
    else:
        print("Device: cpu", flush=True)

    images = image_paths(Path(args.image))
    mem = MemoryLog(args.device)
    tegra = Tegrastats(args.tegrastats_interval, "tegrastats.log") if args.tegrastats else None
    if tegra is not None:
        tegra.start()

    mem.snap("0_start")

    # CUDA context is created here, separately from the model, so its cost is visible.
    if args.device == "cuda":
        torch.zeros(1, device="cuda")
        sync(args.device)
        if args.no_cudnn:
            # set only after CUDA is initialised (setting it earlier aborted on Jetson torch 1.8)
            torch.backends.cudnn.enabled = False
            print("cuDNN: disabled", flush=True)
    mem.snap("1_cuda_context")

    start = time.perf_counter()
    model, preprocess = clip.load(args.model, device=args.device)
    model.eval()
    sync(args.device)
    load_s = time.perf_counter() - start
    mem.snap("2_model_loaded")

    n_total = count_params(model)
    n_image = count_params(model.visual)
    print("\n[Model]")
    print("load time        : {:.2f} s".format(load_s))
    print("dtype            : {} (conv/linear weights)".format(model.dtype))
    print("params total     : {:,} ({:.1f} MB weights)".format(n_total, weight_mb(model)))
    print("params image enc : {:,} ({:.1f} MB)".format(n_image, weight_mb(model.visual)))
    print("params text+rest : {:,}".format(n_total - n_image))

    results = {"model": args.model, "device": args.device, "load_s": load_s,
               "params_total": n_total, "params_image": n_image,
               "weight_mb": weight_mb(model)}

    prompts = ["a photo of a {}".format(name) for name in CLASSES]
    try:
        text_times, image_times, preprocess_times, e2e_times, correct, labelled = run_inference(
            model, preprocess, prompts, images, args, mem)
    except RuntimeError:
        mem.snap("FAILED")
        mem.print_table()
        if tegra is not None:
            tegra.stop()
        raise

    tegra_summary = tegra.stop() if tegra is not None else None
    report(args, results, mem, text_times, image_times, preprocess_times, e2e_times,
           correct, labelled, tegra_summary)


def run_inference(model, preprocess, prompts, images, args, mem):
    with torch.no_grad():
        # ---- text encoder (done once in real use; measured here for its own cost)
        tokens = clip.tokenize(prompts).to(args.device)
        reset_cuda_peak(args.device)
        text_times = time_fn(lambda: model.encode_text(tokens), args.device, args.warmup, args.repeat)
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        sync(args.device)
        mem.snap("3_after_text_encoder")

        # ---- image encoder only, on the first image (batch 1)
        with Image.open(str(images[0])) as first:
            sample = preprocess(first).unsqueeze(0).to(args.device)
        reset_cuda_peak(args.device)
        image_times = time_fn(lambda: model.encode_image(sample), args.device, args.warmup, args.repeat)
        mem.snap("4_after_image_encoder")

        # ---- end-to-end per image: load + preprocess + encode + similarity
        preprocess_times, e2e_times, correct, labelled = [], [], 0, 0
        reset_cuda_peak(args.device)
        print("\n[Predictions]")
        for path in images:
            t0 = time.perf_counter()
            try:
                with Image.open(str(path)) as image:
                    image_tensor = preprocess(image).unsqueeze(0).to(args.device)
            except (OSError, ValueError) as error:
                raise ValueError("Could not read image {}: {}".format(path, error)) from error
            t1 = time.perf_counter()
            image_features = model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            probabilities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            score, index = probabilities[0].max(dim=-1)
            predicted = CLASSES[index.item()]  # .item() also forces GPU sync
            t2 = time.perf_counter()
            preprocess_times.append((t1 - t0) * 1000.0)
            e2e_times.append((t2 - t0) * 1000.0)

            label = filename_label(path)
            if label is not None:
                labelled += 1
                correct += int(label == predicted)
            print("{} | predicted: {} | score: {:.2%} | filename label: {} | {:.1f} ms".format(
                path, predicted, score.item(), label or "unknown", e2e_times[-1]), flush=True)
        mem.snap("5_after_all_images")
    return text_times, image_times, preprocess_times, e2e_times, correct, labelled


def report(args, results, mem, text_times, image_times, preprocess_times, e2e_times,
           correct, labelled, tegra_summary):
    print("\n[Latency, batch 1]")
    stats = {
        "text_encoder_10_prompts": summarize(text_times),
        "image_encoder": summarize(image_times),
        "preprocess_cpu": summarize(preprocess_times),
        "end_to_end_per_image": summarize(e2e_times),
    }
    for name, s in stats.items():
        print_latency(name, s)
    fps = 1000.0 / stats["end_to_end_per_image"]["mean_ms"]
    print("throughput (end-to-end)    {:.2f} images/s".format(fps))
    print("note: first end-to-end image includes no warmup; see max_ms vs median_ms")

    mem.print_table()
    print("process peak RSS: {:.1f} MB".format(process_peak_rss_mb()))
    print("sys_delta = growth of whole-system memory since start (includes CUDA context; "
          "on Jetson this is the real footprint)")

    print("\n[Accuracy]")
    if labelled:
        print("top-1: {}/{} = {:.2%}".format(correct, labelled, correct / labelled))
    else:
        print("no filename labels found")

    if tegra_summary:
        print("\n[tegrastats] (log: tegrastats.log)")
        for key, v in tegra_summary.items():
            print("{:<14} mean {:8.1f} | max {:8.1f}".format(key, v["mean"], v["max"]))

    results.update({
        "latency": stats, "fps_end_to_end": fps,
        "memory": mem.rows, "process_peak_rss_mb": process_peak_rss_mb(),
        "accuracy": {"correct": correct, "labelled": labelled,
                     "top1": correct / labelled if labelled else None},
        "tegrastats": tegra_summary,
        "warmup": args.warmup, "repeat": args.repeat, "num_images": len(images),
    })
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print("\nSaved results to", os.path.abspath(args.json))


if __name__ == "__main__":
    main()
