# Pruning and Quantization of CLIP ViT-B/32: A Zero-Shot Evaluation

**📄 [Final Report (PDF)](Embedded_AI_Final_Project.pdf)** · Embedded AI, Chung-Ang University, Fall 2026

Post-training compression of **CLIP ViT-B/32** for zero-shot classification on the Jetson Nano, with no retraining.

**Pipeline:** CORP structured pruning (20% of image MLP units) → LS-ViT W3A3 quantization → QuAR test-time recalibration.

<p align="center">
  <img src="results/zero_shot_benchmark/fig_accuracy_vs_size.png" width="600">
</p>

# Embedded-AI-Final-Project

Post-training compression of **CLIP ViT-B/32** for zero-shot classification on the Jetson Nano, with no retraining.

**Pipeline:** CORP structured pruning (20% of image MLP units) → LS-ViT W3A3 quantization → QuAR test-time recalibration.

- Only the image encoder is compressed.
- The text encoder stays FP32, and its 10 class embeddings (`"a photo of a {class}"`) are precomputed.
- W3A3 is simulated (fake quantization), so the T4 latency reflects only the effect of pruning.

## Results (T4, CINIC-10 test 90,000 images, zero-shot Top-1)

| Method | Accuracy(%) | Parameter Count | Inference Latency(ms) | Peak Memory(MiB) | Warm-up | Trial Count |
| --- | --- | --- | --- | --- | --- | --- |
| uncompressed | 79.80 | 151.28M | 163.21 | 1424 | 10 | 50 |
| obc | 79.78 | 139.95M | 156.18 | 1293† | 5 | 20 |
| corp | 79.33 | 139.95M | 181.05 | 1288.60 | 5 | 20 |
| corp then AdaRound | 58.19 | 139.99M | 197.21 | 1383† | 5 | 20 |
| corp then Ls-vit | 73.19 | 139.99M | 216.37 | 1387.75 | 5 | 20 |
| corp then Ls-vit with QuAR | 73.19* | 139.99M | 230.90 | 1438.03 | 5 | 20 |

How the numbers were measured:
- **Latency:** image encoder only, one batch of 64×3×224×224, median of the timed runs.
- **Peak memory:** CUDA peak allocation.

† Estimated, not measured. Another model was left on the GPU during the run, so its 534 MiB of weights were subtracted from the measured peak.

On CIFAR-10-C (severity 5), QuAR raises the mean accuracy over 15 corruptions from 50.10% to 55.27%.

<img width="824" height="272" alt="image" src="https://github.com/user-attachments/assets/f95993fb-fddb-42ce-9b59-96548226b320" />
<img width="839" height="334" alt="image" src="https://github.com/user-attachments/assets/abe61745-599e-4cc4-8ba5-4246bb6aaef3" />


## Repository layout

| Path | Contents |
| --- | --- |
| `clip/` | OpenAI CLIP code |
| `pruning/corp.py` | CORP pruning |
| `pruning/baseline/obc.py` | OBC pruning baseline |
| `quant/ls_vit.py`, `quant/activation_quant.py` | LS-ViT W3A3 quantization |
| `quant/baseline/adaround_wa.py` | AdaRound W/A baseline |
| `quant/quar.py` | QuAR test-time adapter |
| `caching/combination_runner.py` | Runs a pruning/quantization combination; saves `stage_N.pt` and evaluates |
| `tools/export_nano_corp2ls_quar.py` | Converts the final model for the Jetson Nano |
| `Nano_Project/` | Jetson Nano inference script, 30 test images, exported model |
| `results/` | Benchmark tables and figures |

## Setup

```bash
pip install -r requirements.txt
```

Data goes under `data/`:
- CINIC-10: the `valid` split for calibration, the `test` split for evaluation.
- CIFAR-10: the python version, at `data/CIFAR-10/cifar-10-batches-py`.

The notebooks also expect the Drive folder `MyDrive/Embedded_AI/models` when run on Colab.

## Commands

### 1. Compression

| Notebook | Output (`models/`) |
| --- | --- |
| `kaggle_corp_then_ls_vit_only_img.ipynb` | `Corp_then_LS_Vit_only_img/stage_1.pt` (CORP), `stage_2.pt` (CORP → LS-ViT W3A3) |
| `colab_bench_generation2eval.ipynb` | `OBC_only_img/stage_1.pt`, `Corp_then_AdaRound_only_img/stage_2.pt` (baselines) |
| `colab_QuAR_img_corruption_test.ipynb` | `quar_statics/*.pt` (QuAR source and test statistics) |

Run each notebook top to bottom on a GPU (T4).

### 2. Benchmark evaluation

| Notebook | What it measures |
| --- | --- |
| `colab_corp_then_LS_Vit_only_img.ipynb` | Uncompressed, CORP, and CORP → LS-ViT: accuracy, latency, peak memory |
| `colab_bench_generation2eval.ipynb` (cells 7–8) | The same metrics for OBC and CORP → AdaRound |
| `colab_QuAR_img_corruption_test.ipynb` | QuAR on CIFAR-10-C and on a continual stream |
| `colab_input_shift_test.ipynb` | Activation distribution-shift analysis |

### 3. Model conversion for the Jetson Nano

The Nano runs Python 3.6 and PyTorch 1.8, so it cannot load the pickled model. The export script writes the final model to `Nano_Project/model/` as a NumPy archive containing:
- 3-bit weight codes and per-channel scales
- activation grids
- QuAR statistics
- text embeddings

```bash
python tools/export_nano_corp2ls_quar.py \
  --checkpoint models/Corp_then_LS_Vit_only_img/stage_2.pt \
  --statics models/quar_statics/CORP+LS-ViT__s47__cumulative__20261209-135825.pt \
  --cifar10-root data/CIFAR-10 --out Nano_Project
```

### 4. Jetson Nano inference

Copy `Nano_Project/` to the Nano. The script needs only `torch`, `numpy` and `Pillow`.

```bash
cd Nano_Project
python3 final_nano_inference_corp2ls_quar.py --all
```

- **Options:** `--count N` for N random images, `--quar {frozen,online,off}`, `--device {cuda,cpu}`.
- **Output:** predictions and per-image latency are appended to `jetson_run_log.txt`.

## Model files

| File | Source |
| --- | --- |
| `models/ViT-B-32.pt` | Official OpenAI weights; `clip.load("ViT-B/32")` downloads them |
| `models/Corp_then_LS_Vit_only_img/` | Compression step 1 |
| `models/OBC_only_img/`, `models/Corp_then_AdaRound_only_img/` | Compression step 1 |
| `models/quar_statics/` | Compression step 1 |
| `Nano_Project/model/corp2ls_w3a3_quar.npz` | Model conversion step 3 |
