"""Synthetic-array metric tests; no satellite imagery or scores are represented."""

import numpy as np
import pytest

from satvision_ai.metrics import masked_metrics


def test_perfect_match_has_infinite_psnr_and_unit_ssim() -> None:
    image = np.full((9, 9), 123, dtype=np.float32)
    metrics = masked_metrics(image, image.copy(), np.ones_like(image, dtype=bool), 16383)
    assert np.isinf(metrics.psnr)
    assert metrics.mae == 0
    assert metrics.ssim == pytest.approx(1.0)
    assert metrics.valid_pixels == 81
    assert metrics.valid_ssim_windows == 9


def test_mask_excludes_invalid_differences_and_nonfinite_values() -> None:
    reference = np.zeros((9, 9), dtype=float)
    prediction = np.zeros((9, 9), dtype=float)
    mask = np.ones((9, 9), dtype=bool)
    mask[:2, :2] = False
    prediction[:2, :2] = np.nan
    prediction[mask] = 5
    metrics = masked_metrics(prediction, reference, mask, 10)
    assert metrics.valid_pixels == 77
    assert metrics.mae == pytest.approx(5.0)
    assert metrics.psnr == pytest.approx(6.020599913)


@pytest.mark.parametrize(
    "pred,ref,mask,data_range,message",
    [
        (np.ones((8, 8, 1)), np.ones((8, 8, 1)), np.ones((8, 8, 1)), 1, "2D"),
        (np.ones((8, 8)), np.ones((7, 8)), np.ones((8, 8)), 1, "identical shapes"),
        (np.ones((8, 8)), np.ones((8, 8)), np.zeros((8, 8)), 1, "no valid pixels"),
        (np.ones((8, 8)), np.ones((8, 8)), np.ones((8, 8)), 0, "data_range"),
        (np.ones((6, 6)), np.ones((6, 6)), np.ones((6, 6)), 1, "at least 7x7"),
    ],
)
def test_metric_input_failures(pred, ref, mask, data_range, message) -> None:
    with pytest.raises(ValueError, match=message):
        masked_metrics(pred, ref, mask, data_range)


def test_mask_with_no_complete_ssim_window_fails() -> None:
    mask = np.zeros((9, 9), dtype=bool)
    mask[:6, :6] = True
    with pytest.raises(ValueError, match="fully valid SSIM window"):
        masked_metrics(np.zeros((9, 9)), np.zeros((9, 9)), mask, 1)


def test_valid_pixel_values_must_fit_declared_range() -> None:
    prediction = np.full((8, 8), 2.0)
    with pytest.raises(ValueError, match=r"\[0, data_range\]"):
        masked_metrics(prediction, np.zeros((8, 8)), np.ones((8, 8)), 1)


def test_learned_metrics_can_score_unclipped_finite_predictions() -> None:
    reference = np.full((9, 9), 10.0)
    prediction = reference.copy()
    prediction[4, 4] = 70000.0
    mask = np.ones((9, 9), dtype=bool)

    result = masked_metrics(
        prediction,
        reference,
        mask,
        65535,
        allow_prediction_outside_range=True,
    )

    assert result.valid_pixels == 81
    assert result.mae > 0
    with pytest.raises(ValueError, match="prediction values"):
        masked_metrics(prediction, reference, mask, 65535)
