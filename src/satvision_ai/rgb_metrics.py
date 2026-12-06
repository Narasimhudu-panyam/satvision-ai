"""Per-channel and pooled metrics for 8-bit RGB synthetic-reference experiments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from satvision_ai.metrics import ImageMetrics, masked_metrics


def _chunked_masked_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray,
    data_range: float,
    row_chunk_size: int,
) -> ImageMetrics:
    """Compute the same 7x7 masked SSIM in row strips to cap working memory."""
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if pred.ndim != 2 or ref.ndim != 2 or mask.ndim != 2:
        raise ValueError("prediction, reference, and valid_mask must be 2D")
    if pred.shape != ref.shape or pred.shape != mask.shape:
        raise ValueError("prediction, reference, and valid_mask must have identical shapes")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")
    if row_chunk_size <= 0:
        raise ValueError("ssim_chunk_rows must be a positive integer")
    if not mask.any():
        raise ValueError("valid_mask contains no valid pixels")
    if not np.isfinite(pred[mask]).all() or not np.isfinite(ref[mask]).all():
        raise ValueError("valid pixels contain non-finite values")
    if (ref[mask] < 0).any() or (ref[mask] > data_range).any():
        raise ValueError("valid reference values must lie in [0, data_range]")
    if min(pred.shape) < 7:
        raise ValueError("images must be at least 7x7 for SSIM")

    difference = pred[mask] - ref[mask]
    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    psnr = math.inf if mse == 0 else float(10.0 * math.log10((data_range**2) / mse))
    ssim_sum = 0.0
    valid_windows = 0
    number_of_window_rows = pred.shape[0] - 6
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    for top in range(0, number_of_window_rows, row_chunk_size):
        stop = min(top + row_chunk_size, number_of_window_rows)
        pred_strip = pred[top : stop + 6]
        ref_strip = ref[top : stop + 6]
        mask_strip = mask[top : stop + 6]
        complete = sliding_window_view(mask_strip, (7, 7)).all(axis=(-1, -2))
        count = int(complete.sum())
        if count == 0:
            continue
        pred_windows = sliding_window_view(pred_strip, (7, 7))[complete]
        ref_windows = sliding_window_view(ref_strip, (7, 7))[complete]
        mean_pred = pred_windows.mean(axis=(-1, -2))
        mean_ref = ref_windows.mean(axis=(-1, -2))
        centered_pred = pred_windows - mean_pred[:, None, None]
        centered_ref = ref_windows - mean_ref[:, None, None]
        variance_pred = np.mean(centered_pred**2, axis=(-1, -2))
        variance_ref = np.mean(centered_ref**2, axis=(-1, -2))
        covariance = np.mean(centered_pred * centered_ref, axis=(-1, -2))
        numerator = (2 * mean_pred * mean_ref + c1) * (2 * covariance + c2)
        denominator = (mean_pred**2 + mean_ref**2 + c1) * (variance_pred + variance_ref + c2)
        ssim_sum += float(np.sum(numerator / denominator, dtype=np.float64))
        valid_windows += count

    if valid_windows == 0:
        raise ValueError("valid_mask contains no fully valid SSIM window")
    return ImageMetrics(
        psnr=psnr,
        ssim=ssim_sum / valid_windows,
        mae=mae,
        valid_pixels=int(mask.sum()),
        valid_ssim_windows=valid_windows,
    )


def rgb_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray | None = None,
    data_range: float = 255.0,
    ssim_chunk_rows: int | None = None,
) -> dict[str, Any]:
    """Compute channel metrics and pooled RGB PSNR/SSIM/MAE with explicit range.

    SSIM is calculated independently per channel with the project's fixed valid
    7x7 population-moment window implementation, then averaged across channels.
    ``ssim_chunk_rows`` evaluates identical windows in row strips to bound memory
    for large display images; ``None`` keeps the original full-image path.
    Pooled PSNR and MAE treat every valid channel sample equally.
    """
    pred = np.asarray(prediction)
    ref = np.asarray(reference)
    if pred.ndim != 3 or ref.ndim != 3 or pred.shape != ref.shape or pred.shape[2] != 3:
        raise ValueError("prediction and reference must have identical [H,W,3] shapes")
    mask = np.ones(pred.shape[:2], dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.shape != pred.shape[:2]:
        raise ValueError("valid_mask must have shape [H,W]")
    if not mask.any():
        raise ValueError("valid_mask contains no valid pixels")

    names = ("red", "green", "blue")
    channels: dict[str, dict[str, float | int]] = {}
    values = []
    for index, name in enumerate(names):
        if ssim_chunk_rows is None:
            metric = masked_metrics(
                pred[..., index], ref[..., index], mask, data_range=data_range,
                allow_prediction_outside_range=True,
            )
        else:
            metric = _chunked_masked_metrics(
                pred[..., index], ref[..., index], mask, data_range, ssim_chunk_rows
            )
        channels[name] = {
            "psnr_db": metric.psnr,
            "ssim": metric.ssim,
            "mae": metric.mae,
            "valid_pixels": metric.valid_pixels,
            "valid_ssim_windows": metric.valid_ssim_windows,
        }
        values.append((pred[..., index][mask].astype(np.float64), ref[..., index][mask].astype(np.float64)))

    difference = np.concatenate([x - y for x, y in values])
    mse = float(np.mean(np.square(difference)))
    pooled_psnr = math.inf if mse == 0 else 10.0 * math.log10((data_range**2) / mse)
    pooled_mae = float(np.mean(np.abs(difference)))
    pooled_ssim = float(np.mean([channels[name]["ssim"] for name in names]))
    return {
        "data_range": float(data_range),
        "valid_pixels": int(mask.sum()),
        "valid_channel_samples": int(mask.sum() * 3),
        "valid_ssim_windows_per_channel": int(channels["red"]["valid_ssim_windows"]),
        "pooled": {
            "psnr_db": pooled_psnr,
            "ssim": pooled_ssim,
            "mae": pooled_mae,
        },
        "channels": channels,
    }
