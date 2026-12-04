"""Small Colab-only checks; run from the project root with python -m tools.check_w3a3_helpers."""

import argparse
from contextlib import redirect_stdout
import inspect
from io import StringIO
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from caching import combination_runner
from clip.model import CLIP
from pruning.baseline.l1 import _narrow_linear_input, _narrow_linear_output, prune_l1
from quant.activation_quant import (
    ActivationQuantizedLinear,
    AffineActivationQuantizer,
    CLIPQuantizedAttention,
    LearnedWeightQuantizer,
    ReconstructionNonFiniteError,
    WeightQuantizationGrid,
    _initialize_activation_scale_projection,
    check_activation_quantizer_state,
    check_reconstruction_finite,
    project_activation_scales,
    reparameterize_layernorm_linear,
    reconstruct_clip_projection,
    search_linear_quantization_parameters,
    search_matmul_activation_parameters,
    verify_clip_activation_quantization,
    verify_clip_weight_quantization,
)
from quant.baseline.rtn import quantize_rtn
from quant.fima_q import _official_dplr_fim_components


def check_runner_quantizer_dispatch():
    options = {
        "weight_bits": 3, "activation_bits": 3, "quant_iterations": 2,
        "method_batch_size": 2, "fima_rank": 1,
    }
    sentinel = object()
    for label, attribute in (
        ("APHQ-ViT", "quantize_aphq_vit"),
        ("FIMA-Q", "quantize_fima_q"),
        ("LS-ViT", "quantize_ls_vit"),
    ):
        quantizer = getattr(combination_runner, attribute)
        signature = inspect.signature(quantizer)

        def verify_arguments(*args, **kwargs):
            signature.bind(*args, **kwargs)
            assert kwargs["weight_bits"] == 3 and kwargs["activation_bits"] == 3
            assert kwargs["optimization_images"] is sentinel
            return sentinel

        with patch.object(combination_runner, attribute, side_effect=verify_arguments):
            result = combination_runner._run_quantizer(
                label, sentinel, sentinel, sentinel, sentinel, options
            )
        assert result is sentinel


def check_attention(device):
    source = nn.MultiheadAttention(16, 4, dropout=0).to(device).eval()
    wrapped = CLIPQuantizedAttention(source).eval()
    values = torch.randn(7, 3, 16, device=device)
    causal = torch.full((7, 7), float("-inf"), device=device).triu(1)
    with torch.no_grad():
        for mask in (None, causal):
            expected = source(values, values, values, need_weights=False, attn_mask=mask)[0]
            actual = wrapped(values, values, values, need_weights=False, attn_mask=mask)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def check_activation_diagnostics(device):
    quantizer = AffineActivationQuantizer(
        3, torch.tensor(1e-6, device=device), torch.tensor(0.0, device=device),
        learn_scale=True,
    )
    named = [("visual.transformer.resblocks.0.attn.probability_quantizer", quantizer)]
    original = quantizer.scale.detach().clone()
    check_activation_quantizer_state(named, phase="post_calibration")
    torch.testing.assert_close(quantizer.scale, original, rtol=0, atol=0)
    optimizer = torch.optim.Adam([quantizer.scale], lr=4e-5)
    quantizer.scale.sum().backward()
    check_activation_quantizer_state(named, phase="backward", iteration=1, check_gradients=True)
    optimizer.step()
    try:
        check_activation_quantizer_state(named, phase="activation_optimizer_step", iteration=1)
    except ValueError as error:
        message = str(error)
        assert named[0][0] in message and "iteration=1" in message
        assert "phase=activation_optimizer_step" in message and "negative_count=1" in message
        assert "nan_count=0" in message and "min=" in message and "max=" in message
    else:
        raise AssertionError("A scale crossing zero in Adam was not diagnosed")
    assert quantizer.scale.item() < 0
    for invalid in (0.0, float("nan"), float("inf")):
        with torch.no_grad():
            quantizer.scale.fill_(invalid)
        try:
            check_activation_quantizer_state(named, phase="inference_verification")
        except (RuntimeError, ValueError) as error:
            assert "scale:" in str(error) and "nan_count=" in str(error)
        else:
            raise AssertionError(f"Invalid scale {invalid} was not diagnosed")
    with torch.no_grad():
        quantizer.scale.copy_(original)
    quantizer.scale.grad = torch.full_like(quantizer.scale, float("nan"))
    try:
        check_activation_quantizer_state(
            named, phase="backward", iteration=7, check_gradients=True,
        )
    except RuntimeError as error:
        assert "scale gradient" in str(error) and "iteration=7" in str(error)
        assert "gradient:" in str(error)
    else:
        raise AssertionError("A non-finite scale gradient was not diagnosed")
    torch.testing.assert_close(quantizer.scale, original, rtol=0, atol=0)


def check_activation_projection(device):
    model = nn.Module()
    model.first = AffineActivationQuantizer(
        3, torch.tensor([0.01, 0.02, 0.03], device=device), torch.zeros(3, device=device),
    )
    model.second = AffineActivationQuantizer(
        3, torch.tensor(0.01, device=device), torch.tensor(0.0, device=device),
    )
    _initialize_activation_scale_projection(model)
    named = [("first", model.first), ("second", model.second)]
    inputs = torch.ones(3, device=device)
    loss = inputs.sum()
    with torch.no_grad():
        model.first.scale.copy_(torch.tensor([-0.01, 0.0, 0.03], device=device))
    project_activation_scales(model, named, phase="test", iteration=1, loss=loss, inputs=inputs)
    torch.testing.assert_close(
        model.first.scale, torch.tensor([1e-4, 1e-4, 0.03], device=device), rtol=0, atol=0,
    )
    assert model.activation_scale_projection["quantizers"]["first"]["intervention_count"] == 1
    assert model.activation_scale_projection["quantizers"]["first"]["projected_element_count"] == 2
    project_activation_scales(model, named, phase="test", iteration=2, loss=loss, inputs=inputs)
    assert model.activation_scale_projection["quantizers"]["first"]["intervention_count"] == 1
    with torch.no_grad():
        model.first.scale[0] = -0.02
        model.second.scale.fill_(float("nan"))
    try:
        project_activation_scales(model, named, phase="test", iteration=3, loss=loss, inputs=inputs)
    except RuntimeError as error:
        assert "second" in str(error) and "iteration=3" in str(error)
    else:
        raise AssertionError("Non-finite scale was not rejected before projection")
    assert model.first.scale[0].item() < 0
    assert model.activation_scale_projection["quantizers"]["first"]["intervention_count"] == 1


def check_nonfinite_reconstruction(device):
    weight = nn.Parameter(torch.ones(1, device=device))
    activation = nn.Parameter(torch.ones(1, device=device))
    weight.grad = torch.full_like(weight, 123.0)
    activation.grad = torch.full_like(activation, 456.0)
    output = StringIO()
    for phase in ("reconstruction_loss", "reconstruction_normalization"):
        with redirect_stdout(output):
            try:
                loss = torch.tensor(float("nan"), device=device)
                check_reconstruction_finite(
                    [("loss", loss)], name="block", phase=phase, iteration=2,
                    loss=loss, inputs=torch.ones(3, device=device),
                    weight_parameters=[weight], activation_parameters=[activation],
                )
            except ReconstructionNonFiniteError as error:
                assert "iteration=2" in str(error) and phase in str(error)
            else:
                raise AssertionError("Non-finite loss/normalization did not raise a fatal error")
    message = output.getvalue()
    assert "weight_gradient_norm=unavailable" in message
    assert "activation_gradient_norm=unavailable" in message
    assert "nan_count=" in message and "std=" in message
    assert "123.0" not in message and "456.0" not in message
    weight.grad.fill_(float("inf"))
    with redirect_stdout(StringIO()):
        try:
            check_activation_quantizer_state(
                [], phase="backward", iteration=3, check_gradients=True,
                loss=torch.ones((), device=device), inputs=torch.ones(3, device=device),
                weight_parameters=[weight],
            )
        except ReconstructionNonFiniteError as error:
            assert "weight gradient" in str(error) and "iteration=3" in str(error)
        else:
            raise AssertionError("Non-finite weight gradient did not stop reconstruction")


def check_runner_nonfinite_stop(device):
    config = {
        "weight_bits": 3, "activation_bits": 3, "pruning_ratio": 0.1, "seed": 42,
        "quantization_options": {"FIMA-Q": {}}, "pruning_options": {"SnapViT": {}},
    }
    manifest = {
        key: "test" for key in (
            "base_weights_fingerprint", "calibration_subset_id", "optimization_subset_id",
            "evaluation_subset_id", "class_tokens_sha256",
        )
    }
    error = ReconstructionNonFiniteError("test non-finite loss")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shared = {
            "id": "test-stage", "path": "quantized/test-stage",
            "directory": root / "quantized" / "test-stage",
            "model_path": root / "quantized" / "test-stage" / "stage_1.pt",
            "metadata_path": root / "quantized" / "test-stage" / "stage_1.json",
            "expected": {},
        }
        with patch.object(combination_runner, "_shared_quantization_cache", return_value=shared), \
                patch.object(combination_runner, "_completed_stage", return_value=None), \
                patch.object(combination_runner, "_run_quantizer", side_effect=error), \
                patch.object(combination_runner, "_run_pruner") as pruner, \
                redirect_stdout(StringIO()):
            try:
                combination_runner._experiment(
                    model=None, baseline=None, order="quant_then_pruning",
                    pruning_method="SnapViT", quant_method="FIMA-Q", images=(),
                    optimization_images=(), tokens=None, loader=None, device=device,
                    config=config, cache_root=root, common_manifest=manifest,
                    code_fingerprint="test",
                )
            except ReconstructionNonFiniteError as caught:
                assert caught is error
            else:
                raise AssertionError("Runner returned a failure instead of stopping the run")
            pruner.assert_not_called()
        failure_paths = list((root / "experiments").glob("*/experiment_result.json"))
        assert len(failure_paths) == 1
        failure = json.loads(failure_paths[0].read_text())
        assert failure["status"] == "failed"
        assert failure["error_type"] == "ReconstructionNonFiniteError"


def check_grid_and_pruning(device):
    linear = nn.Linear(5, 6).to(device).eval()
    activation = AffineActivationQuantizer(
        3, torch.tensor(0.1, device=device), torch.tensor(4.0, device=device)
    )
    linear = ActivationQuantizedLinear(linear, activation, sequence_first=True).eval()
    grid = WeightQuantizationGrid(
        3, torch.full((6, 1), 0.1, device=device), torch.full((6, 1), 4.0, device=device)
    )
    linear.weight_quantization_grid = grid
    with torch.no_grad():
        linear.weight.copy_(grid.quantize(linear.weight))
    assert grid.verify(linear.weight)["valid"]
    off_grid = linear.weight.detach().clone()
    off_grid[0, 0] += 0.025
    assert not grid.verify(off_grid)["valid"]

    values = torch.randn(3, 2, 5, device=device)
    output_indices = [0, 2, 5]
    narrowed_output = _narrow_linear_output(linear, output_indices)
    assert isinstance(narrowed_output, ActivationQuantizedLinear)
    assert narrowed_output.weight_quantization_grid.verify(narrowed_output.weight)["valid"]
    torch.testing.assert_close(narrowed_output(values), linear(values)[..., output_indices])

    input_indices = [0, 2, 4]
    masked = values.clone()
    masked[..., 1] = 0
    masked[..., 3] = 0
    narrowed_input = _narrow_linear_input(linear, input_indices)
    assert isinstance(narrowed_input, ActivationQuantizedLinear)
    assert narrowed_input.weight_quantization_grid.verify(narrowed_input.weight)["valid"]
    torch.testing.assert_close(narrowed_input(masked[..., input_indices]), linear(masked))

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "layer.pt"
        torch.save(narrowed_output, path)
        loaded = torch.load(path, map_location=device, weights_only=False)
        assert isinstance(loaded.input_quantizer, AffineActivationQuantizer)
        assert loaded.weight_quantization_grid.verify(loaded.weight)["valid"]
        torch.testing.assert_close(loaded(values), narrowed_output(values))
    conv_weight = torch.randn(4, 3, 2, 2, device=device)
    conv_scale = torch.full((4, 1, 1, 1), 0.1, device=device)
    conv_zero = torch.full_like(conv_scale, 4)
    rounder = LearnedWeightQuantizer(conv_weight, 3, (conv_scale, conv_zero)).to(device)
    quantized_conv = rounder(hard=True)
    assert quantized_conv.shape == conv_weight.shape
    assert WeightQuantizationGrid(3, conv_scale, conv_zero).verify(quantized_conv)["valid"]
    rounder().square().mean().backward()
    assert rounder.alpha.grad is not None and torch.isfinite(rounder.alpha.grad).all().item()


def check_calibration(device):
    values = torch.randn(4, 3, 6, device=device)
    weight = torch.randn(5, 6, device=device)
    bias = torch.randn(5, device=device)
    weight_grid, activation_grid = search_linear_quantization_parameters(
        values, weight, bias, 3, 3, token_wise=True, candidates=8,
        search_rounds=1, batch_size=2, candidate_batch_size=2,
    )
    assert weight_grid[0].shape == (5, 1)
    assert weight_grid[1].shape == (5, 1)
    assert activation_grid[0].shape == (1, 3, 1)
    for value in (*weight_grid, *activation_grid):
        assert torch.isfinite(value).all().item()
    before = weight.clone()
    no_weight_grid, recalibrated = search_linear_quantization_parameters(
        values, weight, bias, 3, 3, token_wise=True, candidates=8,
        search_rounds=1, batch_size=2, candidate_batch_size=2, fixed_weight=True,
    )
    assert no_weight_grid is None and recalibrated[0].shape == (1, 3, 1)
    assert all(torch.isfinite(value).all().item() for value in recalibrated)
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
    left = torch.randn(4, 2, 3, 4, device=device)
    right = torch.randn(4, 2, 4, 3, device=device)
    left_grid, right_grid = search_matmul_activation_parameters(
        left, right, 3, token_wise=True, candidates=8, search_rounds=1,
        batch_size=2, candidate_batch_size=2,
    )
    assert left_grid[0].shape == (1, 2, 3, 1)
    assert right_grid[0].shape == (1, 2, 1, 3)
    for value in (*left_grid, *right_grid):
        assert torch.isfinite(value).all().item()


def check_reparameterization(device):
    norm = nn.LayerNorm(6).to(device)
    linear = nn.Linear(6, 5).to(device)
    values = torch.randn(4, 3, 6, device=device)
    expected = linear(norm(values)).detach()
    scale = torch.tensor([0.1, 0.2, 0.15, 0.3, 0.05, 0.25], device=device)
    zero = torch.tensor([3, 4, 2, 5, 1, 4], device=device)
    reparameterize_layernorm_linear(norm, linear.weight, linear.bias, scale, zero)
    torch.testing.assert_close(linear(norm(values)), expected, rtol=1e-5, atol=1e-6)


def check_fima_loss(device):
    prediction = torch.tensor([[0.2, -0.5], [0.6, 0.1]], device=device)
    target = torch.zeros_like(prediction)
    deltas = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device)
    gradients = torch.tensor([[0.2, 0.3], [0.5, 0.1]], device=device)
    rank_loss, diagonal_loss = _official_dplr_fim_components(prediction, target, deltas, gradients)
    error = (prediction - target).abs()
    projection = error @ gradients.abs().T
    expected_rank = (projection @ torch.linalg.inv(deltas @ deltas.T) @ projection.T).diagonal().mean()
    expected_diagonal = (error.square() * gradients.abs().mean(dim=0)).mean()
    torch.testing.assert_close(rank_loss, expected_rank)
    torch.testing.assert_close(diagonal_loss, expected_diagonal)


def check_small_clip_baseline(device):
    model = CLIP(
        embed_dim=16, image_resolution=8, vision_layers=1, vision_width=64,
        vision_patch_size=4, context_length=5, vocab_size=10,
        transformer_width=32, transformer_heads=2, transformer_layers=1,
    ).to(device).eval()
    teacher = model
    images = torch.randn(2, 3, 8, 8, device=device)
    tokens = torch.tensor([[1, 2, 3, 4, 0], [4, 3, 2, 1, 0]], device=device)
    mixed_bits = quantize_rtn(
        model, weight_bits=4, activation_bits=3,
        calibration_images=(images,), calibration_tokens=tokens,
    ).eval()
    verify_clip_activation_quantization(mixed_bits, 3)
    verify_clip_weight_quantization(mixed_bits, 4)
    model = quantize_rtn(
        model, weight_bits=3, activation_bits=3,
        calibration_images=(images,), calibration_tokens=tokens,
    ).eval()
    verify_clip_activation_quantization(model, 3)
    verify_clip_weight_quantization(model, 3)
    for encoder, grid in (
        ("image", model.visual.proj_quantization_grid),
        ("text", model.text_projection_quantization_grid),
    ):
        reconstruct_clip_projection(
            model, teacher, encoder, (images,), tokens,
            (grid.scale.transpose(0, 1), grid.zero_point.transpose(0, 1)),
            weight_bits=3, iterations=2, batch_size=2, learning_rate=1e-3,
            regularization=0.01, beta_start=20.0, beta_end=2.0, warmup_fraction=0.2,
        )
    verify_clip_activation_quantization(model, 3)
    verify_clip_weight_quantization(model, 3)
    with torch.no_grad():
        assert torch.isfinite(model(images, tokens)[0]).all().item()
    model = prune_l1(model, 0.25).eval()
    verify_clip_activation_quantization(model, 3)
    verify_clip_weight_quantization(model, 3)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.pt"
        torch.save(model, path)
        loaded = torch.load(path, map_location=device, weights_only=False).eval()
        verify_clip_activation_quantization(loaded, 3)
        verify_clip_weight_quantization(loaded, 3)
        with torch.no_grad():
            torch.testing.assert_close(loaded(images, tokens)[0], model(images, tokens)[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; connect a Colab GPU before running this check")
    torch.manual_seed(42)
    check_runner_quantizer_dispatch()
    check_attention(device)
    check_activation_diagnostics(device)
    check_activation_projection(device)
    check_nonfinite_reconstruction(device)
    check_runner_nonfinite_stop(device)
    check_grid_and_pruning(device)
    check_calibration(device)
    check_reparameterization(device)
    check_fima_loss(device)
    check_small_clip_baseline(device)
    print("W3A3 helper checks passed")


if __name__ == "__main__":
    main()
