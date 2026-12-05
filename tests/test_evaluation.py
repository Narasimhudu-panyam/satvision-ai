"""End-to-end evaluation checks on synthetic PNG arrays, never real satellite results."""

import numpy as np
import pytest
from PIL import Image

from satvision_ai.evaluation import _aggregate_rows, evaluate_scene, evaluate_scene_detailed
from satvision_ai.probav import Scene


def test_scene_evaluation_selects_best_clear_lr_and_applies_masks(tmp_path) -> None:
    hr = np.full((12, 12), 10, dtype=np.uint16)
    hr_mask = np.ones((12, 12), dtype=np.uint8)
    lr_clear = np.full((4, 4), 10, dtype=np.uint16)
    lr_cloudy = np.full((4, 4), 200, dtype=np.uint16)
    qm_clear = np.ones((4, 4), dtype=np.uint8)
    qm_cloudy = np.zeros((4, 4), dtype=np.uint8)
    qm_cloudy[0, 0] = 1
    for name, array in (
        ("HR.png", hr), ("SM.png", hr_mask),
        ("LR001.png", lr_clear), ("QM001.png", qm_clear),
        ("LR002.png", lr_cloudy), ("QM002.png", qm_cloudy),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene("imgset-synthetic", tmp_path, tmp_path / "HR.png", tmp_path / "SM.png", (tmp_path / "LR001.png", tmp_path / "LR002.png"))
    metrics, selected_frame = evaluate_scene(scene, data_range=255)
    assert selected_frame == "LR001.png"
    assert metrics.valid_pixels == 144
    assert metrics.mae == 0
    assert np.isinf(metrics.psnr)


def test_tied_lr_selection_uses_lexical_name_and_combines_quality_masks(tmp_path) -> None:
    hr = np.full((12, 12), 5, dtype=np.uint16)
    hr_mask = np.ones((12, 12), dtype=np.uint8)
    hr_mask[11, 11] = 0
    lr_lexical = np.full((4, 4), 5, dtype=np.uint16)
    lr_other = np.full((4, 4), 100, dtype=np.uint16)
    lr_mask = np.ones((4, 4), dtype=np.uint8)
    lr_mask[0, 0] = 0
    for name, array in (
        ("HR.png", hr),
        ("SM.png", hr_mask),
        ("LR001.png", lr_other),
        ("QM001.png", lr_mask),
        ("LR000.png", lr_lexical),
        ("QM000.png", lr_mask),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene(
        "imgset-synthetic-tie-mask",
        tmp_path,
        tmp_path / "HR.png",
        tmp_path / "SM.png",
        (tmp_path / "LR001.png", tmp_path / "LR000.png"),
    )

    metrics, selected_frame = evaluate_scene(scene, data_range=65535)

    assert selected_frame == "LR000.png"
    assert metrics.valid_pixels == 134


def test_evaluation_preserves_values_above_nominal_14_bit_range(tmp_path) -> None:
    hr = np.full((12, 12), 17000, dtype=np.uint16)
    lr = np.full((4, 4), 17000, dtype=np.uint16)
    clear = np.ones((12, 12), dtype=np.uint8)
    lr_clear = np.ones((4, 4), dtype=np.uint8)
    for name, array in (
        ("HR.png", hr),
        ("SM.png", clear),
        ("LR000.png", lr),
        ("QM000.png", lr_clear),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene(
        "imgset-synthetic-14bit-check",
        tmp_path,
        tmp_path / "HR.png",
        tmp_path / "SM.png",
        (tmp_path / "LR000.png",),
    )

    metrics, row = evaluate_scene_detailed(scene, data_range=65535)

    assert row["hr_max_dn"] == 17000
    assert row["lr_max_dn"] == 17000
    assert row["hr_dtype"] == "uint16"
    assert row["valid_pixel_percent"] == 100
    assert metrics.mae == 0
    assert np.isinf(metrics.psnr)


def test_evaluation_rejects_non_three_x_scene_shape(tmp_path) -> None:
    hr = np.zeros((11, 12), dtype=np.uint16)
    lr = np.zeros((4, 4), dtype=np.uint16)
    for name, array in (
        ("HR.png", hr),
        ("SM.png", np.ones_like(hr, dtype=np.uint8)),
        ("LR000.png", lr),
        ("QM000.png", np.ones_like(lr, dtype=np.uint8)),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene(
        "imgset-synthetic-bad-scale",
        tmp_path,
        tmp_path / "HR.png",
        tmp_path / "SM.png",
        (tmp_path / "LR000.png",),
    )

    with pytest.raises(ValueError, match="do not scale 3x"):
        evaluate_scene(scene, data_range=65535)


def test_aggregate_metrics_use_pooled_pixel_and_window_weights() -> None:
    template = {
        "record_type": "scene",
        "scene_id": "synthetic-only",
        "lr_frame": "LR000.png",
        "lr_height": 128,
        "lr_width": 128,
        "hr_height": 384,
        "hr_width": 384,
        "lr_dtype": "uint16",
        "hr_dtype": "uint16",
        "lr_min_dn": 0,
        "lr_max_dn": 100,
        "hr_min_dn": 0,
        "hr_max_dn": 100,
        "lr_clear_pixels": 1,
        "lr_total_pixels": 1,
        "lr_clear_percent": 100.0,
        "hr_clear_pixels": 10,
        "hr_total_pixels": 10,
        "hr_clear_percent": 100.0,
        "valid_pixels": 2,
        "total_hr_pixels": 10,
        "valid_pixel_percent": 20.0,
        "valid_ssim_windows": 2,
        "psnr": 0.0,
        "ssim": 0.5,
        "mae": 2.0,
        "mse": 4.0,
        "elapsed_seconds": 0.1,
    }
    second = {**template, "scene_id": "synthetic-only-2", "valid_pixels": 6,
              "valid_ssim_windows": 6, "ssim": 1.0, "mae": 1.0, "mse": 1.0}

    aggregate = _aggregate_rows([template, second], data_range=65535)

    assert aggregate["record_type"] == "aggregate_pooled"
    assert aggregate["valid_pixels"] == 8
    assert aggregate["valid_pixel_percent"] == 40
    assert aggregate["mse"] == 1.75
    assert aggregate["mae"] == 1.25
    assert aggregate["ssim"] == 0.875
