"""Build the zero-shot top-1 table (csv / md / tex) and figures (png / pdf) from zs_results.json.

Usage: python results/zero_shot_benchmark/make_report.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "zs_results.json").read_text(encoding="utf-8"))
RESULTS, META = DATA["results"], DATA["meta"]
DATASETS = list(next(iter(RESULTS.values()))["top1"])
BASE = "CLIP ViT-B/32 (FP32)"

# method -> (pruning, W/A of the image encoder, group)
SETTINGS = {
    BASE: ("–", "32/32", "Uncompressed"),
    "OBC": ("OBC 20%", "32/32", "Pruning only"),
    "CORP": ("CORP 20%", "32/32", "Pruning only"),
    "CORP → AdaRound": ("CORP 20%", "3/3", "Pruning + Quantization"),
    "CORP → LS-ViT": ("CORP 20%", "3/3", "Pruning + Quantization"),
    "CORP → LS-ViT + QuAR": ("CORP 20%", "3/3", "Pruning + Quantization"),
}
COLORS = {
    BASE: "#7f7f7f",
    "OBC": "#9ecae1",
    "CORP": "#3182bd",
    "CORP → AdaRound": "#fdae6b",
    "CORP → LS-ViT": "#e6550d",
    "CORP → LS-ViT + QuAR": "#a50f15",
}
METHODS = [m for m in SETTINGS if m in RESULTS]


def avg(method):
    values = RESULTS[method]["top1"]
    return sum(values.values()) / len(values)


rows = []
for m in METHODS:
    r = RESULTS[m]
    rows.append({
        "Method": m, "Pruning": SETTINGS[m][0], "W/A": SETTINGS[m][1],
        "Params (M)": r["image_params"] / 1e6, "Size (MB)": r["image_mb"],
        **{d: r["top1"][d] for d in DATASETS}, "Avg.": avg(m), "Δ Avg.": avg(m) - avg(BASE),
    })
COLS = ["Method", "Pruning", "W/A", "Params (M)", "Size (MB)", *DATASETS, "Avg.", "Δ Avg."]
METRIC_COLS = [*DATASETS, "Avg."]

# rank among compressed models (best bold, second underline)
compressed = [r for r in rows if r["Method"] != BASE]
rank = {}
for c in METRIC_COLS:
    ordered = sorted(compressed, key=lambda r: -r[c])
    rank[(ordered[0]["Method"], c)] = 1
    if len(ordered) > 1:
        rank[(ordered[1]["Method"], c)] = 2


def fmt(r, c):
    v = r[c]
    if isinstance(v, str):
        return v
    if c == "Δ Avg.":
        return "–" if r["Method"] == BASE else f"{v:+.2f}"
    return f"{v:.2f}" if c in METRIC_COLS or c == "Params (M)" else f"{v:.1f}"


# ---- CSV ----
with open(HERE / "zero_shot_top1.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    for r in rows:
        w.writerow([r[c] if isinstance(r[c], str) else round(r[c], 4) for c in COLS])

# ---- Markdown ----
md = ["| " + " | ".join(COLS) + " |", "|" + "|".join([":---"] * 3 + ["---:"] * (len(COLS) - 3)) + "|"]
for i, r in enumerate(rows):
    cells = []
    for c in COLS:
        s = fmt(r, c)
        k = rank.get((r["Method"], c))
        cells.append(f"**{s}**" if k == 1 else f"<u>{s}</u>" if k == 2 else s)
    md.append("| " + " | ".join(cells) + " |")
caption = (f"**Table 1.** Zero-shot top-1 accuracy (%) of CLIP ViT-B/32 image-encoder compression. "
           f"All models compress the image encoder only (text encoder FP32). Prompt: \"a photo of a {{class}}\". "
           f"Test sets: " + ", ".join(f"{k} ({v:,})" for k, v in META["sizes"].items())
           + f". CIFAR-100 (10 cls): seed-{META['seed']} random classes {', '.join(META['cifar100_classes'].values())}. "
           f"Size = image encoder weights (quantized weights at 3 bits, others FP32). "
           f"Best / second-best compressed model in **bold** / <u>underline</u>. "
           f"QuAR: source statistics from CINIC-10 valid, reset per dataset.")
(HERE / "zero_shot_top1.md").write_text(caption + "\n\n" + "\n".join(md) + "\n", encoding="utf-8")

# ---- LaTeX (booktabs) ----
def tex_escape(s):
    return s.replace("→", r"$\rightarrow$").replace("%", r"\%").replace("–", "--").replace("Δ", r"$\Delta$")


tex = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\caption{Zero-shot top-1 accuracy (\%) of compressed CLIP ViT-B/32 image encoders.}",
       r"\label{tab:zero_shot_top1}",
       r"\begin{tabular}{l l c r r " + "r " * len(METRIC_COLS) + "r}", r"\toprule",
       " & ".join(tex_escape(c) for c in COLS) + r" \\", r"\midrule"]
prev_group = None
for r in rows:
    group = SETTINGS[r["Method"]][2]
    if prev_group is not None and group != prev_group:
        tex.append(r"\midrule")
    prev_group = group
    cells = []
    for c in COLS:
        s = tex_escape(fmt(r, c))
        k = rank.get((r["Method"], c))
        cells.append(rf"\textbf{{{s}}}" if k == 1 else rf"\underline{{{s}}}" if k == 2 else s)
    tex.append(" & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE / "zero_shot_top1.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

# ---- Figures ----
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Fig. 1: grouped bars per dataset (+ average)
groups = [*DATASETS, "Avg."]
n = len(METHODS)
width = 0.8 / n
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, m in enumerate(METHODS):
    vals = [RESULTS[m]["top1"][d] for d in DATASETS] + [avg(m)]
    xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
    bars = ax.bar(xs, vals, width * 0.92, label=m, color=COLORS[m], edgecolor="black", linewidth=0.4,
                  hatch="//" if m.endswith("QuAR") else None)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6, rotation=90)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups)
ax.set_ylabel("Zero-shot top-1 (%)")
ax.set_ylim(0, 110)
ax.axvline(len(DATASETS) - 0.5, color="gray", lw=0.6, ls=":")
ax.yaxis.grid(True, lw=0.3, alpha=0.6)
ax.set_axisbelow(True)
ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_zero_shot_top1.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig. 2: accuracy vs image-encoder size
fig, ax = plt.subplots(figsize=(5, 3.6))
MARKERS = {"OBC": ("s", 110), "CORP → LS-ViT + QuAR": ("*", 110)}   # OBC square drawn larger: it sits on the same size/accuracy as CORP
for m in METHODS:
    x, y = RESULTS[m]["image_mb"], avg(m)
    marker, s = MARKERS.get(m, ("o", 55))
    ax.scatter(x, y, s=s, color=COLORS[m], edgecolor="black", linewidth=0.5, zorder=4 if s < 100 or m.endswith("QuAR") else 3,
               marker=marker, label=m)
ax.set_xscale("log")
ax.set_xticks([25, 50, 100, 200, 400])
ax.set_xticklabels(["25", "50", "100", "200", "400"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(20, 450)
ax.set_xlabel("Image encoder size (MB, log scale)")
ax.set_ylabel("Avg. zero-shot top-1 (%)")
ax.grid(True, lw=0.3, alpha=0.6)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_accuracy_vs_size.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

print((HERE / "zero_shot_top1.md").read_text(encoding="utf-8"))
