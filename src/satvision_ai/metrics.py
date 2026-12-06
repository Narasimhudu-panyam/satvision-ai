"""Masked image quality metrics with strict input validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray


@dataclass(frozen=True)
class ImageMetrics:
    """Metric values and the number of pixels contributing to pixel-wise metrics."""

    psnr: float
    ssim: float
    mae: float
    valid_pixels: int
    valid_ssim_windows: int


def masked_metrics(
    prediction: NDArray[np.generic],
    reference: NDArray[np.generic],
    valid_mask: NDArray[np.generic],
    data_range: float,
    window_size: int = 7,
    allow_prediction_outside_range: bool = False,
) -> ImageMetrics:
    """Compute masked PSNR, valid-window SSIM, and MAE on 2D images.

    ``allow_prediction_outside_range`` supports unclipped neural outputs. The
    reference remains required to lie in ``[0, data_range]``; predictions are
    still required to be finite on every valid pixel.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if pred.ndim != 2 or ref.ndim != 2 or mask.ndim != 2:
        raise ValueError("prediction, reference, and valid_mask must be 2D")
    if pred.shape != ref.shape or pred.shape != mask.shape:
        raise ValueError("prediction, reference, and valid_mask must have identical shapes")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if not mask.any():
        raise ValueError("valid_mask contains no valid pixels")
    if not np.isfinite(pred[mask]).all() or not np.isfinite(ref[mask]).all():
        raise ValueError("valid pixels contain non-finite values")
    if (ref[mask] < 0).any() or (ref[mask] > data_range).any():
        raise ValueError("valid reference values must lie in [0, data_range]")
    if not allow_prediction_outside_range and (
        (pred[mask] < 0).any() or (pred[mask] > data_range).any()
    ):
        raise ValueError("valid prediction values must lie in [0, data_range]")

    difference = pred[mask] - ref[mask]
    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    psnr = math.inf if mse == 0 else float(10.0 * math.log10((data_range**2) / mse))

    if min(pred.shape) < window_size:
        raise ValueError(f"images must be at least {window_size}x{window_size} for SSIM")
    pred_windows = sliding_window_view(pred, (window_size, window_size))
    ref_windows = sliding_window_view(ref, (window_size, window_size))
    mask_windows = sliding_window_view(mask, (window_size, window_size))
    complete = mask_windows.all(axis=(-1, -2))
    count = int(complete.sum())
    if count == 0:
        raise ValueError("valid_mask contains no fully valid SSIM window")
    x = pred_windows[complete]
    y = ref_windows[complete]
    mu_x = x.mean(axis=(-1, -2))
    mu_y = y.mean(axis=(-1, -2))
    centered_x = x - mu_x[:, None, None]
    centered_y = y - mu_y[:, None, None]
    variance_x = np.mean(centered_x**2, axis=(-1, -2))
    variance_y = np.mean(centered_y**2, axis=(-1, -2))
    covariance = np.mean(centered_x * centered_y, axis=(-1, -2))
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * covariance + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (variance_x + variance_y + c2)
    ssim = float(np.mean(numerator / denominator))
    return ImageMetrics(psnr, ssim, mae, int(mask.sum()), count)
