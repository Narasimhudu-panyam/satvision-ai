"""Synthetic figure tests must remain visibly distinct from satellite results."""

import numpy as np

from satvision_ai.comparison_visualization import create_task006_comparison


def test_synthetic_comparison_figure_is_not_labeled_as_satellite_data(tmp_path) -> None:
    lr = np.full((4, 4), 10, dtype=np.uint16)
    hr = np.full((12, 12), 10, dtype=np.uint16)
    mask = np.ones((12, 12), dtype=bool)
    lr_mask = np.ones((4, 4), dtype=bool)
    metrics = {
        "bicubic": {"psnr": 99.0, "ssim": 1.0, "mae": 0.0},
        "RRDBNet pretrained": {"psnr": 99.0, "ssim": 1.0, "mae": 0.0},
        "ESRGAN-inspired": {"psnr": 99.0, "ssim": 1.0, "mae": 0.0},
    }

    metadata = create_task006_comparison(
        "synthetic-scene",
        "synthetic-LR.png",
        lr,
        hr.astype(np.float32),
        hr.astype(np.float32),
        hr.astype(np.float32),
        hr,
        lr_mask,
        mask,
        mask,
        mask,
        metrics,
        tmp_path / "synthetic.png",
        data_range=65535,
        synthetic_data=True,
    )

    assert metadata["synthetic_test_data"] is True
    assert metadata["contains_real_satellite_source"] is False
    assert (tmp_path / "synthetic.png").is_file()
    assert (tmp_path / "synthetic.json").is_file()


def test_phase_one_comparison_marks_adversarial_output_as_not_run(tmp_path) -> None:
    lr = np.full((4, 4), 10, dtype=np.uint16)
    hr = np.full((12, 12), 10, dtype=np.uint16)
    mask = np.ones((12, 12), dtype=bool)
    metrics = {
        "bicubic": {"psnr": 99.0, "ssim": 1.0, "mae": 0.0},
        "RRDBNet pretrained": {"psnr": 38.0, "ssim": 0.9, "mae": 20.0},
    }

    metadata = create_task006_comparison(
        "synthetic-phase-one",
        "synthetic-LR.png",
        lr,
        hr.astype(np.float32),
        hr.astype(np.float32),
        None,
        hr,
        np.ones((4, 4), dtype=bool),
        mask,
        mask,
        mask,
        metrics,
        tmp_path / "phase-one.png",
        data_range=65535,
        synthetic_data=True,
    )

    assert set(metadata["metrics"]) == set(metrics)
    assert "ESRGAN-inspired (not run)" in metadata["panels"]
    assert "ESRGAN error (not run)" in metadata["panels"]
