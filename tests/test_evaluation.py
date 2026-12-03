"""End-to-end evaluation checks on synthetic PNG arrays, never real satellite results."""

import numpy as np
from PIL import Image

from satvision_ai.evaluation import evaluate_scene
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
