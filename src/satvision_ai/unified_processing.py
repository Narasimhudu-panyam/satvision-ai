"""Unified, conservative image routing for local satellite-image processing.

The engine is a library layer suitable for later API integration. It does not
start a server, download models, or infer NIR from an image's channel count.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from satvision_ai.image_inspection import (
    DEFAULT_MAX_BANDS,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_PIXELS,
    DecodedImage,
    ImageInspection,
    RasterBackendUnavailable,
    inspect_image,
    read_image,
)
from satvision_ai.metrics import masked_metrics
from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig
from satvision_ai.rgb_inference import (
    MODEL_SCALE,
    load_realesrgan_rgb,
    resolve_device,
    sha256_file,
)

ModelChoice = Literal[
    "auto", "interpolation", "bicubic", "realesrgan_rgb", "rrdbnet_nir", "esrgan_nir"
]

RRDB_MARKER = Path("checkpoints/task006_rrdbnet_pretrained.complete.json")
ESRGAN_MARKER = Path("checkpoints/task006_esrgan.complete.json")
RGB_WEIGHTS = Path("checkpoints/realesrgan/realesr-general-x4v3.pth")
NIR_NORMALIZATION_SCALE = 65535.0
SUPPORTED_SCALES = {2, 3, 4}


@dataclass(frozen=True)
class ModelRoute:
    """Resolved model choice and the constraints that led to it."""

    model: str
    category: str
    scale: int
    native_ai: bool
    method: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProcessingResult:
    """Serializable summary of one image operation."""

    input_path: str
    output_path: str
    input_dimensions: tuple[int, int]
    output_dimensions: tuple[int, int]
    selected_model: str
    scaling_factor: int
    native_ai_scaling: bool
    processing_method: str
    elapsed_seconds: float
    device: str
    warnings: tuple[str, ...]
    reference_metrics: dict[str, Any] | None = None
    peak_cuda_allocated_bytes: int | None = None
    peak_cuda_reserved_bytes: int | None = None
    oom_retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable result."""
        return asdict(self)


@dataclass(frozen=True)
class ProcessedArray:
    """Output pixels and projected validity mask."""

    data: np.ndarray  # HWC, singleton channel for grayscale
    valid_mask: np.ndarray  # HW
    alpha: np.ndarray | None = None


class ModelRegistry:
    """Lazy, local-only model loader that never changes existing checkpoints."""

    def __init__(
        self,
        project_root: str | Path = ".",
        *,
        verify_hashes: bool = True,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.verify_hashes = verify_hashes
        self._models: dict[str, torch.nn.Module] = {}

    def _path(self, configured: Path) -> Path:
        path = configured if configured.is_absolute() else self.project_root / configured
        return path.resolve()

    def available(self, model_name: str) -> bool:
        if model_name == "realesrgan_rgb":
            return self._path(RGB_WEIGHTS).is_file()
        if model_name == "rrdbnet_nir":
            return self._path(RRDB_MARKER).is_file()
        if model_name == "esrgan_nir":
            return self._path(ESRGAN_MARKER).is_file()
        return model_name in {"bicubic", "interpolation"}

    @staticmethod
    def _load_complete_marker(path: Path, phase: str) -> tuple[dict[str, Any], Path]:
        try:
            marker = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise FileNotFoundError(f"required completed model marker is unavailable: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid model completion marker: {path}") from exc
        if marker.get("complete") is not True or marker.get("phase") != phase:
            raise ValueError(f"marker {path} does not certify a completed {phase} model")
        checkpoint_path = Path(marker.get("checkpoint_path", ""))
        if not checkpoint_path.is_absolute():
            checkpoint_path = path.parent.parent / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"model checkpoint referenced by {path} is missing: {checkpoint_path}")
        digest = sha256_file(checkpoint_path)
        if digest != marker.get("checkpoint_sha256"):
            raise ValueError(f"model checkpoint hash does not match completion marker: {checkpoint_path}")
        return marker, checkpoint_path

    def get(self, model_name: str) -> torch.nn.Module:
        """Load and cache an approved model after validating its local weights."""
        if model_name in self._models:
            return self._models[model_name]
        if model_name == "realesrgan_rgb":
            weights = self._path(RGB_WEIGHTS)
            model = load_realesrgan_rgb(weights, verify_hash=self.verify_hashes)
        elif model_name in {"rrdbnet_nir", "esrgan_nir"}:
            marker_rel = RRDB_MARKER if model_name == "rrdbnet_nir" else ESRGAN_MARKER
            marker_file = self._path(marker_rel)
            phase = (
                "rrdbnet_masked_l1_pretraining_complete"
                if model_name == "rrdbnet_nir"
                else "esrgan_inspired_nir_complete"
            )
            marker, checkpoint_path = self._load_complete_marker(marker_file, phase)
            if model_name == "rrdbnet_nir":
                try:
                    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"cannot load RRDBNet checkpoint safely: {exc}") from exc
                config_data = checkpoint.get("model_config", marker.get("model_config"))
                if config_data is None:
                    config_data = json.loads(
                        self._path(Path("configs/task006_pretraining.json")).read_text(encoding="utf-8")
                    )["model"]
                config = RRDBNetConfig(**config_data)
                state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
            else:
                try:
                    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"cannot load ESRGAN generator checkpoint safely: {exc}") from exc
                config = RRDBNetConfig(**checkpoint.get("generator_config", marker["generator_config"]))
                state = checkpoint.get("generator_state_dict")
            if not isinstance(state, dict):
                raise ValueError(f"checkpoint has no valid generator state dictionary: {checkpoint_path}")
            model = RRDBNet(config)
            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                raise ValueError(f"generator checkpoint architecture mismatch: {exc}") from exc
            model.eval()
        else:
            raise ValueError(f"unknown learned model {model_name!r}")
        self._models[model_name] = model.eval()
        return self._models[model_name]


def _metadata_confirms_nir(inspection: ImageInspection, confirm_nir: bool) -> bool:
    return inspection.is_verified_nir or confirm_nir


def route_model(
    inspection: ImageInspection,
    *,
    scale: int,
    model: ModelChoice = "auto",
    confirm_nir: bool = False,
    registry: ModelRegistry | None = None,
) -> ModelRoute:
    """Choose an image path without treating grayscale as NIR by channel count."""
    if scale not in SUPPORTED_SCALES:
        raise ValueError(f"scale must be one of {sorted(SUPPORTED_SCALES)}")
    if model not in {"auto", "interpolation", "bicubic", "realesrgan_rgb", "rrdbnet_nir", "esrgan_nir"}:
        raise ValueError(f"unsupported model choice {model!r}")
    registry = registry or ModelRegistry()
    nir_verified = _metadata_confirms_nir(inspection, confirm_nir)
    warnings_out: list[str] = []

    if model in {"rrdbnet_nir", "esrgan_nir"}:
        if not nir_verified:
            raise ValueError(
                "NIR models require explicit NIR metadata or confirm_nir=True; a single channel is insufficient"
            )
        if inspection.channel_count != 1 or inspection.dtype != "uint16":
            raise ValueError("the trained NIR generators require one-channel uint16 imagery")
        if scale != 3:
            raise ValueError("the trained PROBA-V NIR generators have native x3 scaling only")
        if not registry.available(model):
            raise FileNotFoundError(f"selected NIR model is unavailable: {model}")
        if model == "esrgan_nir":
            warnings_out.append(
                "ESRGAN-inspired NIR results regressed in Task 006 validation PSNR/MAE versus bicubic; manual selection only."
            )
        return ModelRoute(model, "nir", scale, True, "ai", tuple(warnings_out))

    if model == "realesrgan_rgb":
        display_rgb = inspection.format in {"PNG", "JPEG"} and inspection.channel_count in {3, 4}
        geotiff_rgb = inspection.format in {"TIFF", "TIFF/GeoTIFF"} and inspection.channel_count == 3
        if inspection.category != "rgb" or inspection.dtype != "uint8" or not (display_rgb or geotiff_rgb):
            raise ValueError("Real-ESRGAN requires verified 8-bit, three-channel RGB display imagery")
        if scale != MODEL_SCALE:
            raise ValueError("Real-ESRGAN has native x4 scaling; use interpolation for x2 or x3")
        if not registry.available(model):
            raise FileNotFoundError(f"Real-ESRGAN weights are unavailable: {registry._path(RGB_WEIGHTS)}")
        warnings_out.append(
            "Real-ESRGAN was trained for general display imagery; geographic detail is not scientifically verified."
        )
        return ModelRoute(model, "rgb", scale, True, "ai", tuple(warnings_out))

    if model in {"bicubic", "interpolation"}:
        method = "bicubic" if model == "bicubic" else "bilinear"
        if inspection.category == "multispectral":
            method = "bilinear"
            warnings_out.append("Multispectral bands use independent bilinear interpolation; no spectral synthesis is performed.")
        if inspection.category == "nir" and not nir_verified:
            warnings_out.append("NIR metadata was absent; this image is treated as unverified single-band data.")
        return ModelRoute(model, inspection.category, scale, False, method, tuple(warnings_out))

    # Automatic route. RRDBNet is the safer default for validated NIR; the GAN is opt-in.
    display_rgb = inspection.format in {"PNG", "JPEG"} and inspection.channel_count in {3, 4}
    geotiff_rgb = inspection.format in {"TIFF", "TIFF/GeoTIFF"} and inspection.channel_count == 3
    if inspection.category == "rgb" and inspection.dtype == "uint8" and (display_rgb or geotiff_rgb):
        if scale == MODEL_SCALE and registry.available("realesrgan_rgb"):
            warnings_out.append(
                "Real-ESRGAN was trained for general display imagery; geographic detail is not scientifically verified."
            )
            return ModelRoute("realesrgan_rgb", "rgb", scale, True, "ai", tuple(warnings_out))
        if scale == MODEL_SCALE and not registry.available("realesrgan_rgb"):
            warnings_out.append("Real-ESRGAN weights are absent; using bicubic interpolation.")
        elif scale != MODEL_SCALE:
            warnings_out.append("Real-ESRGAN is native x4; the requested factor uses bicubic interpolation.")
        return ModelRoute("bicubic", "rgb", scale, False, "bicubic", tuple(warnings_out))

    if nir_verified and inspection.channel_count == 1 and inspection.dtype == "uint16":
        if scale == 3 and registry.available("rrdbnet_nir"):
            warnings_out.append(
                "RRDBNet learned details are model predictions and are not verified ground truth."
            )
            return ModelRoute("rrdbnet_nir", "nir", scale, True, "ai", tuple(warnings_out))
        warnings_out.append("The compatible NIR RRDBNet is native x3; using conservative interpolation for this request.")
        return ModelRoute("interpolation", "nir", scale, False, "bilinear", tuple(warnings_out))

    if inspection.category == "multispectral":
        warnings_out.append("No AI model is validated for these bands; each band uses bilinear interpolation independently.")
        return ModelRoute("interpolation", "multispectral", scale, False, "bilinear", tuple(warnings_out))
    if inspection.category == "grayscale":
        warnings_out.append("Unknown grayscale is not assumed to be NIR; using bicubic interpolation.")
        return ModelRoute("bicubic", "grayscale", scale, False, "bicubic", tuple(warnings_out))
    warnings_out.append("No compatible learned model was identified; using bilinear interpolation.")
    return ModelRoute("interpolation", inspection.category, scale, False, "bilinear", tuple(warnings_out))


def _resample_mask(mask: np.ndarray, scale: int) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(mask[None, None].astype(np.float32)))
    return F.interpolate(tensor, scale_factor=scale, mode="nearest")[0, 0].numpy() > 0.5


def _resample_alpha(alpha: np.ndarray, scale: int) -> np.ndarray:
    """Preserve alpha sample values with nearest-neighbor expansion."""
    tensor = torch.from_numpy(np.ascontiguousarray(alpha[None, None].astype(np.float32)))
    return torch.round(F.interpolate(tensor, scale_factor=scale, mode="nearest")[0, 0]).byte().numpy()


def _interpolate_tile(data: np.ndarray, valid: np.ndarray, scale: int, method: str) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(data.transpose(2, 0, 1)[None])).to(torch.float32)
    if valid.all():
        return F.interpolate(
            tensor,
            scale_factor=scale,
            mode=method,
            align_corners=False if method in {"bicubic", "bilinear"} else None,
        )[0].permute(1, 2, 0).numpy()
    mask = torch.from_numpy(np.ascontiguousarray(valid[None, None].astype(np.float32)))
    # A normalized bilinear pass prevents nodata values from bleeding into valid pixels.
    weight = F.interpolate(mask, scale_factor=scale, mode="bilinear", align_corners=False)
    numerator = F.interpolate(tensor * mask, scale_factor=scale, mode="bilinear", align_corners=False)
    return (numerator / weight.clamp_min(1e-6))[0].permute(1, 2, 0).numpy()


def _prepare_for_ai(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    result = data.astype(np.float32, copy=True)
    if valid.all():
        return result
    if not valid.any():
        return np.zeros_like(result)
    fill = np.median(result[valid], axis=0)
    result[~valid] = fill
    return result


def _run_model_tile(
    tile: np.ndarray,
    valid: np.ndarray,
    *,
    model: torch.nn.Module,
    model_name: str,
    scale: int,
    device: torch.device,
) -> np.ndarray:
    clean = _prepare_for_ai(tile, valid)
    if model_name == "realesrgan_rgb":
        tensor = torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1)[None]))
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        if device.type == "cuda":
            tensor = tensor.half()
            model = model.half()
        else:
            model = model.float()
        prediction = model(tensor)
        expected = (1, 3, tile.shape[0] * scale, tile.shape[1] * scale)
        if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all():
            raise RuntimeError(f"Real-ESRGAN returned invalid output shape or non-finite pixels: {tuple(prediction.shape)}")
        return prediction[0].float().clamp(0, 1).mul(255).cpu().numpy().transpose(1, 2, 0)
    if model_name in {"rrdbnet_nir", "esrgan_nir"}:
        tensor = torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1)[None]))
        tensor = tensor.to(device=device, dtype=torch.float32).div_(NIR_NORMALIZATION_SCALE)
        prediction = model(tensor)
        expected = (1, 1, tile.shape[0] * scale, tile.shape[1] * scale)
        if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all():
            raise RuntimeError(f"NIR generator returned invalid output shape or non-finite pixels: {tuple(prediction.shape)}")
        return prediction[0].float().mul(NIR_NORMALIZATION_SCALE).cpu().numpy().transpose(1, 2, 0)
    raise ValueError(f"cannot run unknown learned model: {model_name}")


def process_array_tiled(
    image: np.ndarray,
    valid_mask: np.ndarray,
    *,
    route: ModelRoute,
    registry: ModelRegistry | None = None,
    device: str | torch.device = "auto",
    tile_size: int = 256,
    halo: int = 34,
) -> tuple[ProcessedArray, dict[str, Any]]:
    """Upscale HWC pixels in overlapping tiles and crop halo pixels on assembly."""
    data = np.asarray(image)
    mask = np.asarray(valid_mask, dtype=bool)
    if data.ndim != 3 or not data.shape[0] or not data.shape[1] or not data.shape[2]:
        raise ValueError("image array must be a non-empty [H,W,C] array")
    if mask.shape != data.shape[:2]:
        raise ValueError("valid_mask must match the image height and width")
    if not np.issubdtype(data.dtype, np.integer) and not np.issubdtype(data.dtype, np.floating):
        raise TypeError("image dtype must be an integer or floating-point numeric type")
    if not np.isfinite(data).all():
        raise ValueError("image contains non-finite values")
    if tile_size < 1 or halo < (34 if route.model == "realesrgan_rgb" else 2):
        raise ValueError("tile_size must be positive and halo must cover the selected model/interpolator support")
    if route.model == "realesrgan_rgb" and (data.dtype != np.uint8 or data.shape[2] != 3):
        raise ValueError("Real-ESRGAN requires uint8 HWC RGB input")
    if route.model in {"rrdbnet_nir", "esrgan_nir"} and (data.dtype != np.uint16 or data.shape[2] != 1):
        raise ValueError("the PROBA-V NIR models require uint16 HWC single-channel input")
    if data.shape[2] > DEFAULT_MAX_BANDS:
        raise ValueError(f"image has {data.shape[2]} bands; configured limit is {DEFAULT_MAX_BANDS}")

    registry = registry or ModelRegistry()
    use_ai = route.native_ai
    selected_device = resolve_device(device) if use_ai else torch.device("cpu")
    model = registry.get(route.model) if use_ai else None
    current_tile = tile_size
    oom_retries = 0
    peak_allocated: int | None = None
    peak_reserved: int | None = None
    warnings_out = list(route.warnings)

    while True:
        try:
            output = np.zeros(
                (data.shape[0] * route.scale, data.shape[1] * route.scale, data.shape[2]),
                dtype=np.float32,
            )
            output_mask = _resample_mask(mask, route.scale)
            model_data = model.eval().to(selected_device) if model is not None else None
            if selected_device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(selected_device)
            with torch.inference_mode():
                for top in range(0, data.shape[0], current_tile):
                    bottom = min(top + current_tile, data.shape[0])
                    ext_top = max(0, top - halo)
                    ext_bottom = min(data.shape[0], bottom + halo)
                    for left in range(0, data.shape[1], current_tile):
                        right = min(left + current_tile, data.shape[1])
                        ext_left = max(0, left - halo)
                        ext_right = min(data.shape[1], right + halo)
                        tile = data[ext_top:ext_bottom, ext_left:ext_right]
                        tile_mask = mask[ext_top:ext_bottom, ext_left:ext_right]
                        if use_ai:
                            assert model_data is not None
                            prediction = _run_model_tile(
                                tile,
                                tile_mask,
                                model=model_data,
                                model_name=route.model,
                                scale=route.scale,
                                device=selected_device,
                            )
                        else:
                            prediction = _interpolate_tile(tile, tile_mask, route.scale, route.method)
                        out_top = (top - ext_top) * route.scale
                        out_left = (left - ext_left) * route.scale
                        core = prediction[
                            out_top : out_top + (bottom - top) * route.scale,
                            out_left : out_left + (right - left) * route.scale,
                        ]
                        expected = ((bottom - top) * route.scale, (right - left) * route.scale, data.shape[2])
                        if core.shape != expected:
                            raise RuntimeError(f"tile output has shape {core.shape}; expected {expected}")
                        output[
                            top * route.scale : bottom * route.scale,
                            left * route.scale : right * route.scale,
                        ] = core
            if selected_device.type == "cuda":
                torch.cuda.synchronize(selected_device)
                peak_allocated = int(torch.cuda.max_memory_allocated(selected_device))
                peak_reserved = int(torch.cuda.max_memory_reserved(selected_device))
            break
        except RuntimeError as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            if not use_ai or selected_device.type != "cuda" or not is_oom:
                raise
            if torch.cuda.is_available():
                peak_allocated = max(peak_allocated or 0, int(torch.cuda.max_memory_allocated(selected_device)))
                peak_reserved = max(peak_reserved or 0, int(torch.cuda.max_memory_reserved(selected_device)))
            del exc
            gc.collect()
            torch.cuda.empty_cache()
            oom_retries += 1
            if current_tile > 16:
                current_tile = max(16, current_tile // 2)
                continue
            selected_device = torch.device("cpu")
            if model is not None:
                model.float().to(selected_device)
            warnings_out.append("CUDA memory was exhausted; inference recovered on CPU after reducing tile size.")
            current_tile = min(tile_size, 64)
        except BaseException:
            raise

    if data.dtype.kind in "ui":
        limits = np.iinfo(data.dtype)
        output = np.rint(np.clip(output, limits.min, limits.max)).astype(data.dtype)
    else:
        output = output.astype(data.dtype, copy=False)
    result = ProcessedArray(output, output_mask)
    stats: dict[str, Any] = {
        "device": str(selected_device),
        "tile_size": current_tile,
        "halo": halo,
        "oom_retries": oom_retries,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "warnings": tuple(warnings_out),
    }
    return result, stats


def _metrics_against_reference(
    prediction: DecodedImage | ProcessedArray,
    reference: DecodedImage,
    *,
    data_range: float | None,
) -> dict[str, Any]:
    pred = prediction.data
    pred_mask = prediction.valid_mask
    ref = reference.data
    if pred.shape != ref.shape:
        raise ValueError(f"reference dimensions/bands {ref.shape} do not match prediction {pred.shape}")
    if data_range is None:
        if np.issubdtype(ref.dtype, np.integer):
            data_range = float(np.iinfo(ref.dtype).max)
        else:
            raise ValueError("reference_data_range is required for floating-point imagery")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("reference_data_range must be finite and positive")
    valid = pred_mask & reference.valid_mask
    if not valid.any():
        raise ValueError("reference and prediction have no jointly valid pixels")
    per_band: list[dict[str, Any]] = []
    for band in range(pred.shape[2]):
        metric = masked_metrics(
            pred[..., band],
            ref[..., band],
            valid,
            data_range,
            allow_prediction_outside_range=True,
        )
        per_band.append(
            {"psnr_db": metric.psnr, "ssim": metric.ssim, "mae": metric.mae, "valid_pixels": metric.valid_pixels}
        )
    diff = pred.astype(np.float64)[valid] - ref.astype(np.float64)[valid]
    mse = float(np.mean(np.square(diff)))
    return {
        "data_range": data_range,
        "valid_pixels": int(valid.sum()),
        "bands": per_band,
        "pooled": {
            "psnr_db": math.inf if mse == 0 else 10 * math.log10(data_range**2 / mse),
            "ssim": float(np.mean([band["ssim"] for band in per_band])),
            "mae": float(np.mean(np.abs(diff))),
        },
        "protocol": "joint prediction/reference validity mask; per-band 7x7 masked SSIM; explicit dtype range unless supplied",
    }


def _png_pil_image(data: np.ndarray, alpha: np.ndarray | None = None) -> Image.Image:
    if data.shape[2] == 1:
        plane = data[..., 0]
        if plane.dtype == np.uint16 or plane.dtype == np.uint8:
            image = Image.fromarray(plane)
        else:
            raise ValueError("PNG supports uint8 RGB or uint8/uint16 grayscale in this pipeline")
    elif data.shape[2] == 3 and data.dtype == np.uint8:
        image = Image.fromarray(data)
    else:
        raise ValueError("PNG output supports uint8 RGB or uint8/uint16 grayscale; use GeoTIFF for scientific multiband data")
    if alpha is not None:
        if image.mode not in {"RGB", "L"} or alpha.dtype != np.uint8:
            raise ValueError("alpha preservation is supported for 8-bit RGB or grayscale PNG only")
        image.putalpha(Image.fromarray(alpha))
    return image


def _save_raster(
    output_path: Path,
    data: np.ndarray,
    valid_mask: np.ndarray,
    inspection: ImageInspection,
    *,
    alpha: np.ndarray | None,
    source_path: Path,
) -> None:
    if output_path.suffix.lower() in {".tif", ".tiff"}:
        rasterio = _import_rasterio_for_write()
        try:
            with rasterio.open(source_path) as source:
                profile = source.profile.copy()
                profile.update(
                    width=data.shape[1],
                    height=data.shape[0],
                    count=data.shape[2],
                    dtype=str(data.dtype),
                    transform=source.transform * rasterio.Affine.scale(
                        inspection.width / data.shape[1], inspection.height / data.shape[0]
                    ),
                    compress="deflate",
                    tiled=True,
                )
                profile.pop("photometric", None) if data.shape[2] == 1 else None
                with rasterio.open(output_path, "w", **profile) as destination:
                    destination.write(data.transpose(2, 0, 1))
                    destination.write_mask(valid_mask.astype(np.uint8) * 255)
                    destination.update_tags(**source.tags())
                    for band, description in enumerate(source.descriptions, start=1):
                        if description:
                            destination.set_band_description(band, description)
                        tags = source.tags(band)
                        if tags:
                            destination.update_tags(band, **tags)
                    if source.crs:
                        destination.crs = source.crs
        except (OSError, rasterio.errors.RasterioError) as exc:
            raise ValueError(f"failed writing GeoTIFF output {output_path}: {exc}") from exc
    elif output_path.suffix.lower() == ".png":
        _png_pil_image(data, alpha).save(output_path, format="PNG", optimize=True)
    elif output_path.suffix.lower() in {".jpg", ".jpeg"}:
        if data.dtype != np.uint8 or alpha is not None or data.shape[2] not in {1, 3}:
            raise ValueError("JPEG output is limited to opaque uint8 RGB or grayscale; choose PNG/GeoTIFF to preserve data")
        jpeg_data = data[..., 0] if data.shape[2] == 1 else data
        Image.fromarray(jpeg_data).save(output_path, format="JPEG", quality=95, subsampling=0)
    else:
        raise ValueError("output extension must be PNG, JPEG, TIFF, or GeoTIFF")


def _import_rasterio_for_write():
    try:
        import rasterio
    except ImportError as exc:
        raise RasterBackendUnavailable(
            "Writing TIFF/GeoTIFF requires the optional Rasterio/GDAL backend; no dependency was installed."
        ) from exc
    return rasterio


def _process_geotiff_windowed(
    source_path: Path,
    destination: Path,
    inspection: ImageInspection,
    route: ModelRoute,
    *,
    registry: ModelRegistry,
    device: str | torch.device,
    tile_size: int,
    halo: int,
) -> dict[str, Any]:
    """Process a GeoTIFF window by window and write its georeferenced result."""
    rasterio = _import_rasterio_for_write()
    from rasterio.windows import Window

    aggregate: dict[str, Any] = {
        "device": "cpu",
        "tile_size": tile_size,
        "oom_retries": 0,
        "peak_cuda_allocated_bytes": None,
        "peak_cuda_reserved_bytes": None,
        "warnings": list(route.warnings),
    }
    try:
        with rasterio.open(source_path) as source:
            profile = source.profile.copy()
            scale = route.scale
            profile.update(
                width=source.width * scale,
                height=source.height * scale,
                transform=source.transform @ rasterio.Affine.scale(1 / scale, 1 / scale),
                count=source.count,
                dtype=source.dtypes[0],
                compress="deflate",
                tiled=True,
                blockxsize=256,
                blockysize=256,
            )
            if len(set(source.dtypes)) > 1:
                aggregate["warnings"].append(
                    "Input bands use mixed dtypes; GeoTIFF output stores them using the first band's dtype."
                )
            if len(set(source.nodatavals)) > 1:
                aggregate["warnings"].append(
                    "Input bands have distinct nodata values; the shared GeoTIFF validity mask is preserved, but per-band nodata may be constrained by the GeoTIFF driver."
                )
            with rasterio.open(destination, "w", **profile) as target:
                target.update_tags(**source.tags())
                for band in range(1, source.count + 1):
                    description = source.descriptions[band - 1]
                    if description:
                        target.set_band_description(band, description)
                    tags = source.tags(band)
                    if tags:
                        target.update_tags(band, **tags)
                try:
                    target.units = source.units
                    target.scales = source.scales
                    target.offsets = source.offsets
                    target.colorinterp = source.colorinterp
                except (AttributeError, ValueError, rasterio.errors.RasterioError):
                    aggregate["warnings"].append(
                        "Some optional per-band unit/scale/offset/color metadata could not be represented by the output driver."
                    )

                for top in range(0, source.height, tile_size):
                    height = min(tile_size, source.height - top)
                    for left in range(0, source.width, tile_size):
                        width = min(tile_size, source.width - left)
                        ext_top = max(0, top - halo)
                        ext_left = max(0, left - halo)
                        ext_bottom = min(source.height, top + height + halo)
                        ext_right = min(source.width, left + width + halo)
                        read_window = Window(
                            ext_left,
                            ext_top,
                            ext_right - ext_left,
                            ext_bottom - ext_top,
                        )
                        data = source.read(window=read_window).transpose(1, 2, 0)
                        valid = source.dataset_mask(window=read_window) > 0
                        local_route = route
                        processed, stats = process_array_tiled(
                            data,
                            valid,
                            route=local_route,
                            registry=registry,
                            device=device,
                            tile_size=max(data.shape[0], data.shape[1]),
                            halo=halo,
                        )
                        aggregate["device"] = stats["device"]
                        aggregate["oom_retries"] += stats["oom_retries"]
                        aggregate["tile_size"] = min(aggregate["tile_size"], stats["tile_size"])
                        for key in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"):
                            value = stats[key]
                            if value is not None:
                                aggregate[key] = max(aggregate[key] or 0, value)
                        for warning in stats["warnings"]:
                            if warning not in aggregate["warnings"]:
                                aggregate["warnings"].append(warning)

                        crop_top = (top - ext_top) * scale
                        crop_left = (left - ext_left) * scale
                        out_height, out_width = height * scale, width * scale
                        core = processed.data[
                            crop_top : crop_top + out_height,
                            crop_left : crop_left + out_width,
                        ]
                        core_mask = processed.valid_mask[
                            crop_top : crop_top + out_height,
                            crop_left : crop_left + out_width,
                        ]
                        core = core.copy()
                        for band, nodata in enumerate(source.nodatavals):
                            if nodata is not None:
                                core[..., band][~core_mask] = nodata
                        write_window = Window(left * scale, top * scale, out_width, out_height)
                        target.write(core.transpose(2, 0, 1), window=write_window)
                        target.write_mask(core_mask.astype(np.uint8) * 255, window=write_window)
        return aggregate
    except (OSError, rasterio.errors.RasterioError) as exc:
        if destination.exists():
            destination.unlink()
        raise ValueError(f"windowed GeoTIFF processing failed: {exc}") from exc
    except BaseException:
        if destination.exists():
            destination.unlink()
        raise


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    scale: int = 4,
    model: ModelChoice = "auto",
    confirm_nir: bool = False,
    device: str | torch.device = "auto",
    registry: ModelRegistry | None = None,
    tile_size: int = 256,
    halo: int = 34,
    reference_path: str | Path | None = None,
    reference_data_range: float | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_bands: int = DEFAULT_MAX_BANDS,
    max_output_pixels: int = 80_000_000,
) -> ProcessingResult:
    """Inspect, route, upscale and save an image without overwriting outputs.

    References are optional. PSNR/SSIM/MAE are computed only when a reference
    path is supplied and it exactly matches output shape and channel count.
    """
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    if reference_path is not None and Path(reference_path).resolve() == destination.resolve():
        raise ValueError("reference image and output path must differ")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {destination}")
    if source.suffix.lower() in {".tif", ".tiff"} and destination.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("TIFF/GeoTIFF inputs must be written to TIFF/GeoTIFF to preserve bands and georeferencing")
    info = inspect_image(
        source,
        max_file_bytes=max_file_bytes,
        max_pixels=max_pixels,
        max_bands=max_bands,
    )
    output_pixels = info.width * info.height * scale * scale
    if output_pixels > max_output_pixels:
        raise ValueError(
            f"requested output has {output_pixels} pixels; configured limit is {max_output_pixels}"
        )
    registry = registry or ModelRegistry()
    route = route_model(info, scale=scale, model=model, confirm_nir=confirm_nir, registry=registry)
    started = time.perf_counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    alpha: np.ndarray | None = None
    output: ProcessedArray | None = None
    if source.suffix.lower() in {".tif", ".tiff"}:
        stats = _process_geotiff_windowed(
            source,
            destination,
            info,
            route,
            registry=registry,
            device=device,
            tile_size=tile_size,
            halo=halo,
        )
        warnings_out = list(stats["warnings"])
        if info.valid_pixel_percent != 100.0:
            warnings_out.append("Output validity is the nearest-neighbor projection of the input mask; invalid values are masked on write.")
    else:
        decoded = read_image(source, inspection=info)
        output, array_stats = process_array_tiled(
            decoded.data,
            decoded.valid_mask,
            route=route,
            registry=registry,
            device=device,
            tile_size=tile_size,
            halo=halo,
        )
        alpha = _resample_alpha(decoded.alpha, scale) if decoded.alpha is not None else None
        warnings_out = list(array_stats["warnings"])
        stats = array_stats
        if output.data.dtype.kind in "ui" and route.native_ai and route.category == "nir":
            warnings_out.append("NIR output is rounded and bounded only to the stored integer dtype range, not a nominal sensor range.")
        if not output.valid_mask.all():
            warnings_out.append("Output validity is the nearest-neighbor projection of the input mask; invalid values are masked on write.")
            nodata_values = info.nodata_values
            out_data = output.data.copy()
            for band in range(out_data.shape[2]):
                if band < len(nodata_values) and nodata_values[band] is not None:
                    out_data[..., band][~output.valid_mask] = nodata_values[band]
            output = ProcessedArray(out_data, output.valid_mask, alpha)
        _save_raster(destination, output.data, output.valid_mask, info, alpha=alpha, source_path=source)

    metrics: dict[str, Any] | None = None
    if reference_path is not None:
        output_info = inspect_image(
            destination,
            max_file_bytes=max_file_bytes,
            max_pixels=max(max_pixels, output_pixels),
            max_bands=max_bands,
        )
        reference_info = inspect_image(
            reference_path,
            max_file_bytes=max_file_bytes,
            max_pixels=max(max_pixels, output_pixels),
            max_bands=max_bands,
        )
        output_decoded = read_image(destination, inspection=output_info)
        reference = read_image(reference_path, inspection=reference_info)
        metrics = _metrics_against_reference(
            ProcessedArray(output_decoded.data, output_decoded.valid_mask, alpha),
            reference,
            data_range=reference_data_range,
        )
        warnings_out.append(
            "Reference shape and validity are checked, but sensor pairing and geographic registration are caller responsibilities."
        )
    elapsed = time.perf_counter() - started
    return ProcessingResult(
        input_path=str(source),
        output_path=str(destination),
        input_dimensions=(info.width, info.height),
        output_dimensions=(info.width * scale, info.height * scale),
        selected_model=route.model,
        scaling_factor=scale,
        native_ai_scaling=route.native_ai,
        processing_method=route.method,
        elapsed_seconds=elapsed,
        device=stats["device"],
        warnings=tuple(warnings_out),
        reference_metrics=metrics,
        peak_cuda_allocated_bytes=stats["peak_cuda_allocated_bytes"],
        peak_cuda_reserved_bytes=stats["peak_cuda_reserved_bytes"],
        oom_retries=stats["oom_retries"],
    )


__all__ = [
    "ImageInspection",
    "ModelRegistry",
    "ModelRoute",
    "ProcessingResult",
    "RasterBackendUnavailable",
    "inspect_image",
    "process_array_tiled",
    "process_image",
    "read_image",
    "route_model",
]
