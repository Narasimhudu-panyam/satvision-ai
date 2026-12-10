"""Create small display-only previews without modifying scientific outputs."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from PIL import Image


def _display_band(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= mask
    if not valid.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(values[valid], (1.0, 99.0))
    if high <= low:
        high = low + 1.0
    scaled = np.clip((values - low) * (255.0 / (high - low)), 0, 255)
    scaled[~valid] = 0
    return np.rint(scaled).astype(np.uint8)


def _preview_from_tiff(source: Path, max_side: int) -> tuple[Image.Image, tuple[str, ...]]:
    try:
        import rasterio
        from rasterio.enums import Resampling
    except ImportError as exc:
        raise RuntimeError("Rasterio is required to create a TIFF preview") from exc

    notes: list[str] = []
    with rasterio.open(source) as dataset:
        scale = min(1.0, max_side / max(dataset.width, dataset.height))
        out_h = max(1, round(dataset.height * scale))
        out_w = max(1, round(dataset.width * scale))
        indexes = [1] if dataset.count < 3 else [1, 2, 3]
        sample = dataset.read(
            indexes=indexes,
            out_shape=(len(indexes), out_h, out_w),
            masked=True,
            resampling=Resampling.average,
        )
        valid = ~np.ma.getmaskarray(sample)
        # Convert before filling so integer rasters can represent NaN in masked cells.
        array = np.asarray(sample.astype(np.float32).filled(np.nan), dtype=np.float32)
        if len(indexes) == 1:
            channel = _display_band(array[0], valid[0])
            preview = Image.fromarray(channel, mode="L").convert("RGB")
            if dataset.count > 1:
                notes.append("Preview displays only the first raster band.")
        else:
            channels = [_display_band(array[index], valid[index]) for index in range(3)]
            preview = Image.fromarray(np.stack(channels, axis=-1), mode="RGB")
            notes.append("Preview displays the first three stored bands with independent display stretches; band colors are not asserted to be true RGB.")
    return preview, tuple(notes)


def create_display_preview(source: Path, destination: Path, *, max_side: int = 1600) -> tuple[str, ...]:
    """Write an 8-bit JPEG derivative for browsers, retaining the source intact."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    notes: tuple[str, ...] = ()
    if source.suffix.lower() in {".tif", ".tiff"}:
        preview, notes = _preview_from_tiff(source, max_side)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                if image.mode in {"I", "I;16", "I;16B", "F"}:
                    preview = Image.fromarray(_display_band(np.asarray(image)), mode="L").convert("RGB")
                    notes = ("Preview uses an 8-bit percentile stretch; the processed source retains its native data type.",)
                else:
                    preview = image.convert("RGB")
    preview.save(destination, format="JPEG", quality=88, optimize=True)
    return notes
