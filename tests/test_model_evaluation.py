"""Synthetic protocol-sharing tests; no satellite scores are asserted."""

import numpy as np
import pytest
import torch
from PIL import Image

from satvision_ai.model_evaluation import evaluate_model_scene
from satvision_ai.probav import Scene


class NearestConstantSR(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(inputs, scale_factor=3, mode="nearest")


class FixedSR(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shape = (inputs.shape[0], 1, inputs.shape[-2] * 3, inputs.shape[-1] * 3)
        return torch.full(shape, self.value, dtype=inputs.dtype, device=inputs.device)


def test_model_evaluation_uses_task004_frame_and_valid_mask_protocol(tmp_path) -> None:
    hr = np.full((12, 12), 20000, dtype=np.uint16)
    hr_mask = np.ones((12, 12), dtype=np.uint8)
    hr_mask[11, 11] = 0
    lr = np.full((4, 4), 20000, dtype=np.uint16)
    lr_mask = np.ones((4, 4), dtype=np.uint8)
    lr_mask[0, 0] = 0
    for name, array in (
        ("HR.png", hr),
        ("SM.png", hr_mask),
        ("LR001.png", lr),
        ("QM001.png", lr_mask),
        ("LR000.png", lr),
        ("QM000.png", lr_mask),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene(
        "imgset-synthetic-model-eval",
        tmp_path,
        tmp_path / "HR.png",
        tmp_path / "SM.png",
        (tmp_path / "LR001.png", tmp_path / "LR000.png"),
    )

    row = evaluate_model_scene(NearestConstantSR(), scene, device=torch.device("cpu"))

    assert row["lr_frame"] == "LR000.png"
    assert row["valid_pixels"] == 134
    assert row["valid_pixel_percent"] == 100 * 134 / 144
    assert row["metric_protocol"].startswith("Task 004 masked")


def test_model_evaluation_preserves_unclipped_outputs_and_fixed_mask(tmp_path) -> None:
    hr = np.full((12, 12), 20000, dtype=np.uint16)
    mask = np.ones((12, 12), dtype=np.uint8)
    lr = np.full((4, 4), 20000, dtype=np.uint16)
    lr_mask = np.ones((4, 4), dtype=np.uint8)
    for name, array in (
        ("HR.png", hr),
        ("SM.png", mask),
        ("LR000.png", lr),
        ("QM000.png", lr_mask),
    ):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene("imgset-synthetic-unclipped", tmp_path, tmp_path / "HR.png", tmp_path / "SM.png", (tmp_path / "LR000.png",))

    row = evaluate_model_scene(FixedSR(70000 / 65535), scene, device=torch.device("cpu"))

    assert row["valid_pixels"] == 144
    assert row["valid_pixel_percent"] == 100
    assert row["mae"] == pytest.approx(50000, abs=0.01)


def test_model_evaluation_rejects_nonfinite_valid_predictions(tmp_path) -> None:
    hr = np.full((12, 12), 20000, dtype=np.uint16)
    mask = np.ones((12, 12), dtype=np.uint8)
    lr = np.full((4, 4), 20000, dtype=np.uint16)
    for name, array in (("HR.png", hr), ("SM.png", mask), ("LR000.png", lr), ("QM000.png", mask[:4, :4])):
        Image.fromarray(array).save(tmp_path / name)
    scene = Scene("imgset-synthetic-nonfinite", tmp_path, tmp_path / "HR.png", tmp_path / "SM.png", (tmp_path / "LR000.png",))

    with pytest.raises(ValueError, match="non-finite values on valid pixels"):
        evaluate_model_scene(FixedSR(float("nan")), scene, device=torch.device("cpu"))
