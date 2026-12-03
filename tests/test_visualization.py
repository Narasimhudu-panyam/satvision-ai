"""Visualization tests use synthetic arrays and explicitly label output as synthetic."""

import json

import numpy as np
from PIL import Image

from satvision_ai.probav import Scene
from satvision_ai.visualization import create_scene_visualization


def test_visualization_is_labeled_synthetic_and_writes_display_artifacts(tmp_path) -> None:
    scene_dir = tmp_path / "imgset-synthetic"
    scene_dir.mkdir()
    for name, array in (
        ("HR.png", np.full((384, 384), 400, dtype=np.uint16)),
        ("SM.png", np.ones((384, 384), dtype=np.uint8)),
        ("LR001.png", np.full((128, 128), 300, dtype=np.uint16)),
        ("QM001.png", np.ones((128, 128), dtype=np.uint8)),
    ):
        Image.fromarray(array).save(scene_dir / name)
    scene = Scene("imgset-synthetic", scene_dir, scene_dir / "HR.png", scene_dir / "SM.png", (scene_dir / "LR001.png",))
    output = tmp_path / "visualization.png"

    metadata = create_scene_visualization(scene, output, synthetic_data=True)
    saved_metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert output.is_file()
    assert metadata["synthetic_test_data"] is True
    assert saved_metadata["contains_model_prediction"] is False
