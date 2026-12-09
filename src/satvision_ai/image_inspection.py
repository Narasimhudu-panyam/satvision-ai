"""Format-aware image inspection with an optional Rasterio GeoTIFF backend.

Rasterio is imported only for TIFF inputs. PNG/JPEG inspection and processing do
not require geospatial libraries. No image is classified as NIR from its band
count alone.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DEFAULT_MAX_FILE_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
DEFAULT_MAX_BANDS = 32


class RasterBackendUnavailable(RuntimeError):
    """Raised when a TIFF requires the optional Rasterio/GDAL backend."""


@dataclass(frozen=True)
class GeographicMetadata:
    """Spatial reference and pixel-grid metadata, when present."""

    crs: str | None = None
    affine_transform: tuple[float, ...] | None = None
    bounds: tuple[float, float, float, float] | None = None
    resolution: tuple[float, float] | None = None
    driver: str | None = None


@dataclass(frozen=True)
class ImageInspection:
    """Decoded input properties safe to return from a service boundary."""

    path: str
    format: str
    width: int
    height: int
    channel_count: int
    dtype: str
    bit_depth_per_channel: tuple[int, ...]
    category: str
    spectral_bands: tuple[str | None, ...]
    spectral_band: str | None
    geographic: GeographicMetadata
    nodata_values: tuple[float | int | None, ...]
    valid_pixel_percent: float
    metadata: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable inspection information."""
        result = asdict(self)
        result["spectral_bands"] = list(self.spectral_bands)
        result["bit_depth_per_channel"] = list(self.bit_depth_per_channel)
        result["nodata_values"] = list(self.nodata_values)
        return result

    @property
    def is_verified_nir(self) -> bool:
        """Whether file metadata explicitly labels its single band as NIR."""
        return self.spectral_band == "NIR"


@dataclass(frozen=True)
class DecodedImage:
    """In-memory band-first-independent image data and pixel validity."""

    data: np.ndarray  # HWC, with a singleton final axis for grayscale
    valid_mask: np.ndarray  # HW, shared across bands
    inspection: ImageInspection
    alpha: np.ndarray | None = None


def _png_header(path: Path) -> tuple[int, int] | None:
    """Read PNG bit-depth and color-type fields after checking the IHDR header."""
    if path.suffix.lower() != ".png":
        return None
    with path.open("rb") as stream:
        header = stream.read(26)
    if (
        len(header) < 26
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
    ):
        raise ValueError(f"malformed PNG header: {path}")
    return header[24], header[25]


def _bit_depth(dtype: np.dtype[Any]) -> int:
    return int(np.dtype(dtype).itemsize * 8)


def _is_nir(value: str | None) -> bool:
    return bool(value and re.search(r"(^|[^A-Z])NIR([^A-Z]|$)|NEAR[_ -]?INFRARED", value.upper()))


def _category(
    channel_count: int,
    dtype: str,
    image_format: str,
    color_interpretation: tuple[str, ...] = (),
    spectral_band: str | None = None,
) -> str:
    if spectral_band == "NIR" and channel_count == 1:
        return "nir"
    if image_format in {"PNG", "JPEG"} and channel_count in {3, 4} and dtype == "uint8":
        return "rgb"
    if channel_count == 1:
        return "grayscale"
    if image_format == "PNG" and channel_count == 2:
        return "grayscale"
    rgb_names = {"RED", "GREEN", "BLUE"}
    if channel_count >= 3 and rgb_names.issubset(set(color_interpretation)) and dtype == "uint8":
        return "rgb"
    return "multispectral"


def _check_limits(
    path: Path,
    max_file_bytes: int,
    max_pixels: int,
    max_bands: int,
) -> None:
    if max_file_bytes <= 0 or max_pixels <= 0 or max_bands <= 0:
        raise ValueError("image resource limits must be positive")
    if not path.is_file():
        raise FileNotFoundError(f"input image does not exist: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"input image is empty: {path}")
    if size > max_file_bytes:
        raise ValueError(f"input file is {size} bytes; configured limit is {max_file_bytes}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"unsupported image extension {path.suffix!r}; supported: PNG, JPEG, TIFF, GeoTIFF"
        )


def _open_rasterio():
    try:
        import rasterio
    except ImportError as exc:
        raise RasterBackendUnavailable(
            "TIFF/GeoTIFF support needs Rasterio (with its GDAL wheel); it is not installed. "
            "Install only after approval, then rerun the TIFF checks."
        ) from exc
    return rasterio


def _inspect_tiff(path: Path, max_pixels: int, max_bands: int) -> ImageInspection:
    rasterio = _open_rasterio()
    try:
        with rasterio.open(path) as source:
            width, height, count = source.width, source.height, source.count
            if width <= 0 or height <= 0 or count <= 0:
                raise ValueError("TIFF has empty dimensions or no raster bands")
            if width * height > max_pixels:
                raise ValueError(
                    f"TIFF has {width * height} pixels; configured limit is {max_pixels}"
                )
            if count > max_bands:
                raise ValueError(f"TIFF has {count} bands; configured limit is {max_bands}")
            tags = {str(k): str(v) for k, v in source.tags().items()}
            band_tags = [source.tags(index) for index in range(1, count + 1)]
            descriptions = tuple(source.descriptions or (None,) * count)
            names = tuple(
                next(
                    (
                        str(candidate)
                        for candidate in (
                            descriptions[index],
                            band_tags[index].get("long_name"),
                            band_tags[index].get("band_name"),
                            band_tags[index].get("description"),
                        )
                        if candidate
                    ),
                    None,
                )
                for index in range(count)
            )
            for key, value in tags.items():
                if key.lower() in {"spectral_band", "band_name", "band", "sensor_band"}:
                    for index, name in enumerate(names):
                        if name is None and count == 1:
                            names = (value,)
                            break
            for index, values in enumerate(band_tags, start=1):
                for key, value in values.items():
                    tags[f"band_{index}:{key}"] = str(value)
            nir = "NIR" if count == 1 and (
                _is_nir(names[0])
                or _is_nir(tags.get("spectral_band"))
                or _is_nir(tags.get("band_name"))
            ) else None
            mask = source.dataset_mask()
            valid_percent = float(np.count_nonzero(mask)) * 100.0 / float(mask.size)
            transform = source.transform
            crs = source.crs.to_string() if source.crs else None
            geo = GeographicMetadata(
                crs=crs,
                affine_transform=tuple(float(x) for x in transform)[:6],
                bounds=(
                    float(source.bounds.left),
                    float(source.bounds.bottom),
                    float(source.bounds.right),
                    float(source.bounds.top),
                ),
                resolution=(float(source.res[0]), float(source.res[1])),
                driver=str(source.driver),
            )
            dtype = str(source.dtypes[0]) if len(set(source.dtypes)) == 1 else "mixed"
            bits = tuple(_bit_depth(np.dtype(item)) for item in source.dtypes)
            nodata = tuple(None if item is None else float(item) for item in source.nodatavals)
            color = tuple(str(item.name).upper() for item in source.colorinterp)
            category = _category(count, dtype, "TIFF", color, nir)
            return ImageInspection(
                path=str(path),
                format="TIFF/GeoTIFF" if crs or source.transform != rasterio.Affine.identity() else "TIFF",
                width=width,
                height=height,
                channel_count=count,
                dtype=dtype,
                bit_depth_per_channel=bits,
                category=category,
                spectral_bands=names,
                spectral_band=nir,
                geographic=geo,
                nodata_values=nodata,
                valid_pixel_percent=valid_percent,
                metadata=tags,
            )
    except (OSError, rasterio.errors.RasterioError) as exc:
        raise ValueError(f"cannot decode TIFF/GeoTIFF {path}: {exc}") from exc


def inspect_image(
    path: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_bands: int = DEFAULT_MAX_BANDS,
) -> ImageInspection:
    """Inspect PNG/JPEG/TIFF dimensions, dtype, category, masks and metadata.

    TIFF inspection uses Rasterio's optional GDAL-backed reader. The library is
    not imported for PNG/JPEG. A one-channel TIFF is only labelled NIR when its
    explicit band metadata identifies NIR.
    """
    source = Path(path)
    _check_limits(source, max_file_bytes, max_pixels, max_bands)
    if source.suffix.lower() in {".tif", ".tiff"}:
        return _inspect_tiff(source, max_pixels, max_bands)
    png_fields = _png_header(source)
    if png_fields and png_fields[0] == 16 and png_fields[1] in {2, 4, 6}:
        raise ValueError(
            "16-bit RGB/RGBA or grayscale-alpha PNG is not decoded losslessly by the installed Pillow path; "
            "use TIFF/GeoTIFF to preserve scientific samples"
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as opened:
                image_format = str(opened.format or "").upper()
                if image_format not in {"PNG", "JPEG"}:
                    raise ValueError(f"file content is {image_format or 'unknown'}, not PNG or JPEG")
                header_width, header_height = opened.size
                if (
                    header_width <= 0
                    or header_height <= 0
                    or header_width * header_height > max_pixels
                ):
                    raise ValueError(
                        f"image dimensions {header_width}x{header_height} exceed the configured {max_pixels}-pixel limit"
                    )
                oriented = ImageOps.exif_transpose(opened.copy())
                oriented.load()
                width, height = oriented.size
                if width <= 0 or height <= 0 or width * height > max_pixels:
                    raise ValueError(
                        f"image dimensions {width}x{height} exceed the configured {max_pixels}-pixel limit"
                    )
                mode = oriented.mode
                if mode == "1":
                    raise ValueError("1-bit grayscale PNG is unsupported; export explicitly as 8-bit grayscale")
                if mode in {"RGB", "RGBA"}:
                    channels = 3 if mode == "RGB" else 4
                elif mode == "LA":
                    channels = 2
                elif mode == "P":
                    channels = 3 if "transparency" not in oriented.info else 4
                elif mode in {"1", "L", "I", "F", "I;16", "I;16B", "I;16L"}:
                    channels = 1
                else:
                    raise ValueError(
                        f"unsupported image mode {mode!r}; convert explicitly to RGB or grayscale"
                    )
                inspected_image = oriented
                if mode == "P":
                    inspected_image = oriented.convert(
                        "RGBA" if "transparency" in oriented.info else "RGB"
                    )
                sample = np.asarray(inspected_image).copy()
                if sample.ndim == 3 and sample.shape[-1] == 4:
                    valid = sample[..., 3] > 0
                elif sample.ndim == 3 and sample.shape[-1] == 2:
                    valid = sample[..., 1] > 0
                else:
                    valid = np.ones((height, width), dtype=bool)
                dtype = sample.dtype
                bit_depth = png_fields[0] if png_fields else _bit_depth(dtype)
                if png_fields and png_fields[0] == 16 and channels == 1:
                    dtype = np.dtype("uint16")
                if mode == "P":
                    # Palette expansion produces logical 8-bit color channels.
                    bit_depth = 8
                band_names = tuple(["red", "green", "blue"] + (["alpha"] if channels == 4 else [])) if channels > 1 else (None,)
                if "spectral_band" in oriented.info or "band_name" in oriented.info:
                    label = str(oriented.info.get("spectral_band", oriented.info.get("band_name")))
                else:
                    label = None
                nir = "NIR" if channels == 1 and _is_nir(label) else None
                metadata = {
                    str(key): str(value)
                    for key, value in oriented.info.items()
                    if isinstance(value, (str, int, float, bool))
                }
                category = _category(channels, str(dtype), image_format, spectral_band=nir)
                return ImageInspection(
                    path=str(source),
                    format=image_format,
                    width=width,
                    height=height,
                    channel_count=channels,
                    dtype=str(dtype),
                    bit_depth_per_channel=tuple([bit_depth] * channels),
                    category=category,
                    spectral_bands=band_names,
                    spectral_band=nir,
                    geographic=GeographicMetadata(),
                    nodata_values=tuple([None] * channels),
                    valid_pixel_percent=float(np.count_nonzero(valid)) * 100.0 / valid.size,
                    metadata=metadata,
                )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError(f"cannot safely decode image {source}: {exc}") from exc


def read_image(
    path: str | Path,
    *,
    inspection: ImageInspection | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_bands: int = DEFAULT_MAX_BANDS,
) -> DecodedImage:
    """Decode supported imagery as HWC data with a shared validity mask."""
    source = Path(path)
    info = inspection or inspect_image(
        source,
        max_file_bytes=max_file_bytes,
        max_pixels=max_pixels,
        max_bands=max_bands,
    )
    if source.suffix.lower() in {".tif", ".tiff"}:
        rasterio = _open_rasterio()
        try:
            with rasterio.open(source) as dataset:
                data = dataset.read().transpose(1, 2, 0)
                valid = dataset.dataset_mask() > 0
        except (OSError, rasterio.errors.RasterioError) as exc:
            raise ValueError(f"cannot read TIFF/GeoTIFF {source}: {exc}") from exc
        return DecodedImage(data=data, valid_mask=valid, inspection=info)
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened.copy())
            image.load()
            if image.mode == "P":
                has_alpha = "transparency" in image.info
                image = image.convert("RGBA" if has_alpha else "RGB")
            array = np.asarray(image).copy()
            alpha = None
            if array.ndim == 2:
                data = array[..., None]
                valid = np.ones(array.shape, dtype=bool)
            elif array.ndim == 3 and array.shape[-1] in {2, 3, 4}:
                if array.shape[-1] == 4:
                    alpha = array[..., 3].copy()
                    valid = alpha > 0
                    data = array[..., :3]
                elif array.shape[-1] == 2:
                    alpha = array[..., 1].copy()
                    valid = alpha > 0
                    data = array[..., :1]
                else:
                    data = array
                    valid = np.ones(array.shape[:2], dtype=bool)
            else:
                raise ValueError(f"unsupported decoded image shape: {array.shape}")
            if image.mode == "I" and _bit_depth(np.dtype(data.dtype)) == 32 and np.all(
                (data >= 0) & (data <= 65535)
            ):
                data = data.astype(np.uint16)
            return DecodedImage(data=data, valid_mask=valid, inspection=info, alpha=alpha)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"cannot decode image {source}: {exc}") from exc
