"""Colab check: python -m tools.check_precision_titles."""

from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from caching.combination_runner import plot_comparison
from caching.combination_runner_fixed import plot_comparison as legacy_plot_comparison


def result(label, precision):
    item = {
        "label": label,
        "status": "complete",
        "Top-1 accuracy (%)": 50,
        "state_dict file size (bytes)": 100,
        "File ratio original/model (x)": 1,
        "Parameter count": 10,
        "Parameter bytes": 40,
        "Target sparsity (zero/total)": {"percent": 0},
        "All sparsity (zero/total)": {"percent": 0},
        "MLP neurons kept (image/text)": {"image": 1, "text": 1},
        "MLP neurons removed": {"image": 0, "text": 0},
        "Pruning ratio (image)": 0,
        "Pruning ratio (text)": 0,
        "Image latency median/batch (ms)": 1,
        "Timed trials sum (ms)": 1,
        "CUDA peak allocated (MB)": 1,
        "Parameter dtype counts": {"torch.float32": 10},
    }
    if precision is not None:
        item["Run quantization precision"] = {
            "weight_bits": precision[0], "activation_bits": precision[1],
        }
    return item


def check(plot, results, suffix):
    with patch.object(plt, "show"):
        plot(results, "Comparison")
    figure = plt.gcf()
    assert figure._suptitle.get_text() == f"Comparison ({suffix})"
    axes = [axis for axis in figure.axes if axis.get_visible()]
    assert len(axes) == 14
    assert all(axis.get_title().endswith(f" ({suffix})") for axis in axes)
    plt.close(figure)


def main():
    for plot in (plot_comparison, legacy_plot_comparison):
        check(plot, [result("Original", (3, 3)), result("RTN", (3, 3))], "W3A3")
        check(plot, [result("W3A3", (3, 3)), result("W4A3", (4, 3))], "mixed precision")
        check(plot, [result("W3A3", (3, 3)), result("Old", None)], "mixed or unknown precision")
        check(plot, [result("Old", None)], "precision unavailable")
    print("Graph precision title checks passed")


if __name__ == "__main__":
    main()
