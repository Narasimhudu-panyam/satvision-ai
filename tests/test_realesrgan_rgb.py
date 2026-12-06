"""RGB Real-ESRGAN interface tests with synthetic tensors and images only."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from satvision_ai.models.realesrgan_rgb import SRVGGNetCompact
from satvision_ai.rgb_inference import (
    REQUIRED_TILE_PAD,
    load_realesrgan_rgb,
    read_rgb_image,
    resolve_device,
    upscale_rgb_array,
    upscale_rgb_file,
)
from satvision_ai.rgb_metrics import rgb_metrics


class NearestX4(nn.Module):
    """Deterministic test-only upsampler; it is not a satellite model result."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.interpolate(inputs, scale_factor=4, mode="nearest")


class SimulatedCudaOOM(nn.Module):
    """Synthetic failure injector for the OOM-to-CPU recovery path."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.is_cuda:
            raise torch.cuda.OutOfMemoryError("synthetic test OOM")
        return F.interpolate(inputs, scale_factor=4, mode="nearest")


def test_official_compact_architecture_supports_rgb_x4() -> None:
    model = SRVGGNetCompact(num_feat=4, num_conv=2).eval()
    inputs = torch.rand(1, 3, 7, 11)
    with torch.inference_mode():
        output = model(inputs)
    assert output.shape == (1, 3, 28, 44)
    assert torch.isfinite(output).all()
    assert "body.0.weight" in model.state_dict()
    assert "body.6.weight" in model.state_dict()


def test_rgb_x4_tiling_covers_non_square_image_and_preserves_channels() -> None:
    rgb = np.zeros((17, 23, 3), dtype=np.uint8)
    rgb[..., 0] = 240
    rgb[..., 1] = 80
    rgb[..., 2] = 10
    output, stats = upscale_rgb_array(
        rgb,
        NearestX4(),
        device="cpu",
        tile_size=7,
        tile_pad=REQUIRED_TILE_PAD,
    )
    assert output.shape == (68, 92, 3)
    assert np.all(output[..., 0] == 240)
    assert np.all(output[..., 1] == 80)
    assert np.all(output[..., 2] == 10)
    assert stats.device == "cpu"
    assert stats.peak_cuda_allocated_bytes is None


def test_halo_tiled_output_agrees_with_whole_image_on_local_model() -> None:
    torch.manual_seed(3)
    model = SRVGGNetCompact(num_feat=4, num_conv=2).eval()
    rgb = np.random.default_rng(7).integers(0, 256, size=(257, 269, 3), dtype=np.uint8)
    whole, _ = upscale_rgb_array(rgb, model, device="cpu", tile_size=128, tile_pad=34)
    tiled, _ = upscale_rgb_array(rgb, model, device="cpu", tile_size=64, tile_pad=34)
    assert tiled.shape == whole.shape
    assert np.max(np.abs(tiled.astype(np.int16) - whole.astype(np.int16))) <= 1


def test_rgb_cpu_output_is_repeatable_for_fixed_model_and_input() -> None:
    torch.manual_seed(19)
    model = SRVGGNetCompact(num_feat=4, num_conv=2).eval()
    rgb = np.random.default_rng(23).integers(0, 256, size=(31, 43, 3), dtype=np.uint8)
    first, _ = upscale_rgb_array(rgb, model, device="cpu", tile_size=16, tile_pad=34)
    second, _ = upscale_rgb_array(rgb, model, device="cpu", tile_size=16, tile_pad=34)
    assert np.array_equal(first, second)


def test_jpeg_file_inference_preserves_rgb_order_and_native_output_size(tmp_path) -> None:
    rgb = np.empty((19, 27, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 230, 100, 25
    source = tmp_path / "input.jpg"
    output = tmp_path / "output.jpg"
    Image.fromarray(rgb, "RGB").save(source, quality=100, subsampling=0)
    upscale_rgb_file(source, output, NearestX4(), device="cpu", tile_size=9, tile_pad=34)
    with Image.open(output) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.mode == "RGB"
        assert decoded.size == (108, 76)
        channels = np.asarray(decoded, dtype=np.uint8).mean(axis=(0, 1))
    assert channels[0] > channels[1] > channels[2]


def test_rgb_array_rejects_wrong_dtype_shape_scale_and_insufficient_halo() -> None:
    with pytest.raises(ValueError, match="uint8"):
        upscale_rgb_array(np.zeros((8, 8, 3), dtype=np.uint16), NearestX4(), device="cpu")
    with pytest.raises(ValueError, match="native x4"):
        upscale_rgb_array(np.zeros((8, 8, 3), dtype=np.uint8), NearestX4(), device="cpu", scale=3)
    with pytest.raises(ValueError, match="tile_pad"):
        upscale_rgb_array(np.zeros((8, 8, 3), dtype=np.uint8), NearestX4(), device="cpu", tile_pad=3)
    with pytest.raises(ValueError, match=r"\[H,W,3\]"):
        upscale_rgb_array(np.zeros((8, 8), dtype=np.uint8), NearestX4(), device="cpu")


def test_rgb_png_alpha_and_icc_are_retained_and_existing_output_is_not_overwritten(tmp_path) -> None:
    rgb = np.zeros((9, 13, 3), dtype=np.uint8)
    rgb[..., 0] = 190
    alpha = np.full((9, 13), 127, dtype=np.uint8)
    source = tmp_path / "source.png"
    destination = tmp_path / "upscaled.png"
    Image.fromarray(np.dstack((rgb, alpha)), "RGBA").save(source)
    decoded = read_rgb_image(source)
    assert decoded.rgb.shape == (9, 13, 3)
    assert decoded.alpha is not None and np.all(decoded.alpha == 127)

    path, _ = upscale_rgb_file(
        source,
        destination,
        NearestX4(),
        device="cpu",
        tile_size=5,
        tile_pad=REQUIRED_TILE_PAD,
    )
    with Image.open(path) as result:
        assert result.mode == "RGBA"
        assert result.size == (52, 36)
        assert np.asarray(result)[..., 3].shape == (36, 52)
    with pytest.raises(FileExistsError, match="overwrite"):
        upscale_rgb_file(source, destination, NearestX4(), device="cpu")


def test_rgb_png_jpeg_and_scientific_inputs_are_validated(tmp_path) -> None:
    rgb = np.full((12, 20, 3), 120, dtype=np.uint8)
    png = tmp_path / "rgb.png"
    jpg = tmp_path / "rgb.jpg"
    Image.fromarray(rgb, "RGB").save(png)
    Image.fromarray(rgb, "RGB").save(jpg)
    assert read_rgb_image(png).image_format == "PNG"
    assert read_rgb_image(jpg).image_format == "JPEG"

    scientific = tmp_path / "uint16.png"
    Image.fromarray(np.full((12, 20), 9000, dtype=np.uint16)).save(scientific)
    with pytest.raises(ValueError, match="bit depth.*8-bit"):
        read_rgb_image(scientific)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_rgb_image(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="PNG or JPEG"):
        read_rgb_image(tmp_path / "image.tif")


def test_grayscale_and_multispectral_inputs_are_rejected_without_conversion(tmp_path) -> None:
    grayscale = tmp_path / "gray.jpg"
    Image.fromarray(np.full((11, 15), 80, dtype=np.uint8), "L").save(grayscale)
    with pytest.raises(ValueError, match="not RGB"):
        read_rgb_image(grayscale)
    multispectral = np.zeros((11, 15, 6), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\[H,W,3\]"):
        upscale_rgb_array(multispectral, NearestX4(), device="cpu")


def test_rgb_metrics_perfect_case_and_mask_failures() -> None:
    reference = np.zeros((12, 15, 3), dtype=np.uint8)
    mask = np.ones((12, 15), dtype=bool)
    metrics = rgb_metrics(reference.copy(), reference, mask, data_range=255)
    assert metrics["pooled"]["psnr_db"] == float("inf")
    assert metrics["pooled"]["ssim"] == pytest.approx(1.0)
    assert metrics["pooled"]["mae"] == 0.0
    assert metrics["valid_channel_samples"] == 12 * 15 * 3
    with pytest.raises(ValueError, match="no valid pixels"):
        rgb_metrics(reference, reference, np.zeros((12, 15), dtype=bool))
    with pytest.raises(ValueError, match=r"identical \[H,W,3\]"):
        rgb_metrics(reference, reference[:, :, :2])


def test_chunked_rgb_metrics_match_full_7x7_protocol_with_invalid_mask_windows() -> None:
    rng = np.random.default_rng(41)
    reference = rng.integers(0, 256, size=(79, 91, 3), dtype=np.uint8)
    prediction = np.clip(reference.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    mask = np.ones(reference.shape[:2], dtype=bool)
    mask[::13, ::17] = False
    whole = rgb_metrics(prediction, reference, mask, data_range=255)
    chunked = rgb_metrics(prediction, reference, mask, data_range=255, ssim_chunk_rows=11)
    assert chunked["valid_pixels"] == whole["valid_pixels"]
    assert chunked["valid_ssim_windows_per_channel"] == whole["valid_ssim_windows_per_channel"]
    for metric in ("psnr_db", "ssim", "mae"):
        assert chunked["pooled"][metric] == pytest.approx(whole["pooled"][metric], abs=1e-12)


def test_cpu_device_is_available_and_unavailable_cuda_is_clear(monkeypatch) -> None:
    assert resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")


def test_missing_weights_fail_with_download_instruction(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="download_realesrgan_rgb_weights.py"):
        load_realesrgan_rgb(tmp_path / "missing.pth")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch CUDA device is unavailable")
def test_compact_rgb_model_cuda_tiled_forward_is_finite() -> None:
    model = SRVGGNetCompact(num_feat=4, num_conv=1).eval()
    source = np.full((9, 15, 3), 100, dtype=np.uint8)
    result, stats = upscale_rgb_array(
        source,
        model,
        device="cuda",
        tile_size=7,
        tile_pad=REQUIRED_TILE_PAD,
    )
    assert result.shape == (36, 60, 3)
    assert np.isfinite(result).all()
    assert stats.device.startswith("cuda")
    assert stats.peak_cuda_allocated_bytes is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch CUDA device is unavailable")
def test_cuda_oom_retries_with_smaller_tiles_then_falls_back_to_cpu() -> None:
    source = np.full((9, 15, 3), 75, dtype=np.uint8)
    result, stats = upscale_rgb_array(
        source,
        SimulatedCudaOOM(),
        device="cuda",
        tile_size=64,
        tile_pad=REQUIRED_TILE_PAD,
    )
    assert result.shape == (36, 60, 3)
    assert np.all(result == 75)
    assert stats.cpu_fallback
    assert stats.device == "cpu"
    assert stats.oom_retries > 0
    assert stats.peak_cuda_allocated_bytes is not None
