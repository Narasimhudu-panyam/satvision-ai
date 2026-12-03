"""Image interpolation helpers used by baseline methods."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def bicubic_upsample(
    image: NDArray[np.generic],
    output_shape: tuple[int, int],
    data_range: float | None = None,
) -> NDArray[np.float32]:
    """Upsample a 2D image with Pillow's bicubic kernel, preserving float values.

    ``output_shape`` is (height, width). When ``data_range`` is given, the result
    is clipped to [0, data_range], appropriate for nonnegative reflectance data.
    """
    array = np.asarray(image)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.number):
        raise ValueError("image must be a numeric 2D array")
    if not np.isfinite(array).all():
        raise ValueError("image contains non-finite values")
    height, width = output_shape
    if height <= 0 or width <= 0:
        raise ValueError("output_shape dimensions must be positive")
    if height < array.shape[0] or width < array.shape[1]:
        raise ValueError("output_shape must not downsample either image dimension")
    if data_range is not None and data_range <= 0:
        raise ValueError("data_range must be positive")
    source = Image.fromarray(array.astype(np.float32, copy=False), mode="F")
    resized = source.resize((width, height), resample=Image.Resampling.BICUBIC)
    result = np.asarray(resized, dtype=np.float32).copy()
    if data_range is not None:
        np.clip(result, 0.0, data_range, out=result)
    return result


def nearest_upsample_mask(mask: NDArray[np.generic], output_shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Upsample a PROBA-V clear-pixel map without inventing fractional validity."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if output_shape[0] <= 0 or output_shape[1] <= 0:
        raise ValueError("output_shape dimensions must be positive")
    source = Image.fromarray((array == 1).astype(np.uint8) * 255, mode="L")
    resized = source.resize((output_shape[1], output_shape[0]), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) == 255
