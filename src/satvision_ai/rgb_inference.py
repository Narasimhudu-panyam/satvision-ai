"""Dependency-light, RGB-only inference for the official Real-ESRGAN x4v3 model."""

from __future__ import annotations

import gc
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from satvision_ai.models.realesrgan_rgb import SRVGGNetCompact

MODEL_NAME = "realesr-general-x4v3"
MODEL_SCALE = 4
WEIGHT_SIZE_BYTES = 4_885_111
WEIGHT_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"
WEIGHT_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.5.0/realesr-general-x4v3.pth"
)
REQUIRED_TILE_PAD = 34  # half the 69-pixel input receptive field of the 34-convolution model


@dataclass(frozen=True)
class RGBImage:
    """Decoded display RGB image and optional alpha/profile metadata."""

    rgb: np.ndarray
    alpha: np.ndarray | None
    image_format: str
    icc_profile: bytes | None


@dataclass(frozen=True)
class RGBInferenceStats:
    """Timing, device, tiling, and CUDA allocator measurements for one inference."""

    elapsed_seconds: float
    device: str
    tile_size: int
    tile_pad: int
    oom_retries: int
    cpu_fallback: bool
    peak_cuda_allocated_bytes: int | None
    peak_cuda_reserved_bytes: int | None
    cuda_total_memory_bytes: int | None


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve CPU/CUDA choices without assuming CUDA is usable."""
    if isinstance(device, str) and device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or a CUDA device such as 'cuda:0'")
    return resolved


def load_realesrgan_rgb(weights_path: Path, verify_hash: bool = True) -> SRVGGNetCompact:
    """Load only the pinned, official general-scene RGB x4v3 checkpoint safely."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Real-ESRGAN weights not found at {weights_path}; run "
            "scripts/download_realesrgan_rgb_weights.py"
        )
    size = weights_path.stat().st_size
    if size != WEIGHT_SIZE_BYTES:
        raise ValueError(f"unexpected Real-ESRGAN checkpoint size: {size} bytes")
    if verify_hash:
        actual_hash = sha256_file(weights_path)
        if actual_hash != WEIGHT_SHA256:
            raise ValueError(
                f"Real-ESRGAN checkpoint SHA-256 mismatch: expected {WEIGHT_SHA256}, "
                f"got {actual_hash}"
            )
    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cannot safely load Real-ESRGAN checkpoint {weights_path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise TypeError("Real-ESRGAN checkpoint must be a mapping")
    state = checkpoint.get("params_ema", checkpoint.get("params"))
    if not isinstance(state, dict):
        raise TypeError("Real-ESRGAN checkpoint has neither params_ema nor params")
    model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"checkpoint does not match the official RGB x4v3 architecture: {exc}") from exc
    return model.eval()


def _png_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(26)
    if len(header) < 26 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"invalid PNG header: {path}")
    return header[24], header[25]


def read_rgb_image(path: Path) -> RGBImage:
    """Read an 8-bit RGB/RGBA PNG or JPEG; reject scientific/high-bit-depth imagery."""
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("RGB inference accepts PNG or JPEG only; TIFF/GeoTIFF and multispectral input are rejected")
    if not path.is_file():
        raise FileNotFoundError(f"RGB input image does not exist: {path}")

    if path.suffix.lower() == ".png":
        bit_depth, color_type = _png_header(path)
        if bit_depth != 8:
            raise ValueError(
                f"PNG bit depth is {bit_depth}; this display-RGB model accepts 8-bit images only and "
                "will not convert 16-bit scientific data"
            )
        if color_type not in {2, 3, 6}:
            raise ValueError("grayscale or unsupported PNG color type; provide an explicit RGB export")

    try:
        with Image.open(path) as opened:
            if opened.format not in {"PNG", "JPEG"}:
                raise ValueError(f"unsupported image format {opened.format!r}; expected PNG or JPEG")
            if opened.format == "JPEG" and opened.mode != "RGB":
                raise ValueError(f"JPEG mode {opened.mode!r} is not RGB; CMYK/grayscale is not converted silently")
            if opened.mode in {"I", "F", "I;16", "I;16B", "I;16L"}:
                raise ValueError(f"image mode {opened.mode!r} is high-bit-depth/scientific, not display RGB")
            has_transparency = "transparency" in opened.info
            if opened.mode not in {"RGB", "RGBA", "P"}:
                raise ValueError(f"image mode {opened.mode!r} is not RGB/RGBA/palette RGB")
            image = ImageOps.exif_transpose(opened.copy())
            profile = opened.info.get("icc_profile")
            image_format = opened.format
            if image.mode == "P":
                image = image.convert("RGBA" if has_transparency else "RGB")
            alpha = np.asarray(image.getchannel("A"), dtype=np.uint8).copy() if image.mode == "RGBA" else None
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except Image.DecompressionBombError as exc:
        raise ValueError(f"image exceeds Pillow's safe pixel limit: {path}") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
        raise ValueError(f"decoded input is not a non-empty HxWx3 RGB image: {rgb.shape}")
    return RGBImage(rgb=rgb, alpha=alpha, image_format=str(image_format), icc_profile=profile)


def _is_cuda_oom(error: RuntimeError) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _run_tiled(
    image: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    tile_size: int,
    tile_pad: int,
    scale: int,
) -> np.ndarray:
    height, width, _ = image.shape
    output = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
    for top in range(0, height, tile_size):
        bottom = min(top + tile_size, height)
        input_top = max(0, top - tile_pad)
        input_bottom = min(height, bottom + tile_pad)
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            input_left = max(0, left - tile_pad)
            input_right = min(width, right + tile_pad)
            tile = image[input_top:input_bottom, input_left:input_right]
            tensor = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1)[None]))
            tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
            if device.type == "cuda":
                tensor = tensor.half()
            prediction = model(tensor)
            expected = (1, 3, tile.shape[0] * scale, tile.shape[1] * scale)
            if tuple(prediction.shape) != expected:
                raise RuntimeError(
                    f"model returned {tuple(prediction.shape)}; expected {expected} for native x{scale}"
                )
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Real-ESRGAN produced non-finite RGB values")
            crop_top = (top - input_top) * scale
            crop_left = (left - input_left) * scale
            core = prediction[
                0,
                :,
                crop_top : crop_top + (bottom - top) * scale,
                crop_left : crop_left + (right - left) * scale,
            ]
            core = core.float().clamp_(0.0, 1.0).mul_(255.0).round().byte()
            output[top * scale : bottom * scale, left * scale : right * scale] = (
                core.permute(1, 2, 0).cpu().numpy()
            )
            del tensor, prediction, core
    return output


def upscale_rgb_array(
    image: np.ndarray,
    model: torch.nn.Module,
    device: str | torch.device = "auto",
    tile_size: int = 128,
    tile_pad: int = REQUIRED_TILE_PAD,
    scale: int = MODEL_SCALE,
) -> tuple[np.ndarray, RGBInferenceStats]:
    """Upscale an 8-bit HWC RGB array with halo-overlapped tiles and OOM recovery."""
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB input must be a uint8 array with shape [H,W,3]; scientific data is unsupported")
    if min(rgb.shape[:2]) <= 0:
        raise ValueError("RGB input dimensions must be positive")
    if scale != MODEL_SCALE:
        raise ValueError(f"{MODEL_NAME} has native x{MODEL_SCALE} scaling; requested x{scale} is unsupported")
    if tile_size < 1 or tile_pad < REQUIRED_TILE_PAD:
        raise ValueError(f"tile_size must be positive and tile_pad must be at least {REQUIRED_TILE_PAD}")

    selected_device = resolve_device(device)
    model.eval().to(selected_device)
    model = model.half() if selected_device.type == "cuda" else model.float()
    started = time.perf_counter()
    retries = 0
    current_tile = tile_size
    cpu_fallback = False
    peak_allocated = peak_reserved = total_memory = None

    while True:
        if selected_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(selected_device)
            total_memory = int(torch.cuda.get_device_properties(selected_device).total_memory)
        try:
            with torch.inference_mode():
                output = _run_tiled(rgb, model, selected_device, current_tile, tile_pad, scale)
            if selected_device.type == "cuda":
                torch.cuda.synchronize(selected_device)
                peak_allocated = max(peak_allocated or 0, int(torch.cuda.max_memory_allocated(selected_device)))
                peak_reserved = max(peak_reserved or 0, int(torch.cuda.max_memory_reserved(selected_device)))
            break
        except RuntimeError as exc:
            if selected_device.type != "cuda" or not _is_cuda_oom(exc):
                raise
            peak_allocated = max(peak_allocated or 0, int(torch.cuda.max_memory_allocated(selected_device)))
            peak_reserved = max(peak_reserved or 0, int(torch.cuda.max_memory_reserved(selected_device)))
            del exc
            gc.collect()
            torch.cuda.empty_cache()
            retries += 1
            if current_tile > 16:
                current_tile = max(16, current_tile // 2)
                continue
            selected_device = torch.device("cpu")
            model = model.float().to(selected_device)
            cpu_fallback = True
            current_tile = min(tile_size, 64)
    elapsed = time.perf_counter() - started
    return output, RGBInferenceStats(
        elapsed_seconds=elapsed,
        device=str(selected_device),
        tile_size=current_tile,
        tile_pad=tile_pad,
        oom_retries=retries,
        cpu_fallback=cpu_fallback,
        peak_cuda_allocated_bytes=peak_allocated,
        peak_cuda_reserved_bytes=peak_reserved,
        cuda_total_memory_bytes=total_memory,
    )


def upscale_rgb_file(
    input_path: Path,
    output_path: Path,
    model: torch.nn.Module,
    device: str | torch.device = "auto",
    tile_size: int = 128,
    tile_pad: int = REQUIRED_TILE_PAD,
) -> tuple[Path, RGBInferenceStats]:
    """Upscale an RGB PNG/JPEG without overwriting files or converting scientific input."""
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {destination}")
    if destination.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("output extension must be PNG or JPEG")
    decoded = read_rgb_image(source)
    if decoded.alpha is not None and destination.suffix.lower() in {".jpg", ".jpeg"}:
        raise ValueError("RGBA input requires PNG output to preserve its alpha channel")
    output, stats = upscale_rgb_array(
        decoded.rgb, model, device=device, tile_size=tile_size, tile_pad=tile_pad
    )
    image = Image.fromarray(output, mode="RGB")
    if decoded.alpha is not None:
        alpha = Image.fromarray(decoded.alpha, mode="L").resize(
            (output.shape[1], output.shape[0]), Image.Resampling.BICUBIC
        )
        image.putalpha(alpha)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {}
    if decoded.icc_profile:
        save_kwargs["icc_profile"] = decoded.icc_profile
    if destination.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(destination, format="JPEG", quality=95, subsampling=0, **save_kwargs)
    else:
        image.save(destination, format="PNG", optimize=True, **save_kwargs)
    return destination, stats
