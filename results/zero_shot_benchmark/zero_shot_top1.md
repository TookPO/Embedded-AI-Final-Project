**Table 1.** Zero-shot top-1 accuracy (%) of CLIP ViT-B/32 image-encoder compression. All models compress the image encoder only (text encoder FP32). Prompt: "a photo of a {class}". Test sets: CIFAR-10 (10,000), CIFAR-100 (10 cls) (1,000), STL-10 (8,000), CINIC-10 (90,000). CIFAR-100 (10 cls): seed-42 random classes bear, bus, butterfly, castle, cup, elephant, girl, streetcar, telephone, wardrobe. Size = image encoder weights (quantized weights at 3 bits, others FP32). Best / second-best compressed model in **bold** / <u>underline</u>. QuAR: source statistics from CINIC-10 valid, reset per dataset.

| Method | Pruning | W/A | Params (M) | Size (MB) | CIFAR-10 | CIFAR-100 (10 cls) | STL-10 | CINIC-10 | Avg. | Δ Avg. |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 (FP32) | – | 32/32 | 87.85 | 335.1 | 88.80 | 90.40 | 97.36 | 79.80 | 89.09 | – |
| OBC | OBC 20% | 32/32 | 76.52 | 291.9 | **88.63** | <u>90.90</u> | <u>95.50</u> | **79.78** | **88.70** | -0.39 |
| CORP | CORP 20% | 32/32 | 76.52 | 291.9 | <u>88.40</u> | **91.50** | **95.55** | <u>79.33</u> | <u>88.69</u> | -0.40 |
| CORP → AdaRound | CORP 20% | 3/3 | 76.56 | 28.0 | 66.99 | 48.90 | 47.05 | 58.19 | 55.28 | -33.81 |
| CORP → LS-ViT | CORP 20% | 3/3 | 76.56 | 28.0 | 82.82 | 80.60 | 78.31 | 73.19 | 78.73 | -10.36 |
| CORP → LS-ViT + QuAR | CORP 20% | 3/3 | 76.56 | 28.0 | 82.36 | 76.60 | 78.34 | 73.19 | 77.62 | -11.47 |
