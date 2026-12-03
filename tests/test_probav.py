"""Synthetic temporary-file checks; never interpreted as real PROBA-V outcomes."""

import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from satvision_ai.probav import (
    discover_scenes,
    inspect_scene,
    prepare_subset,
    safe_extract_zip,
    split_scenes,
)


def write_scene(root: Path, scene_id: str) -> None:
    directory = root / "train" / "NIR" / scene_id
    directory.mkdir(parents=True)
    Image.fromarray(np.ones((12, 12), dtype=np.uint16)).save(directory / "HR.png")
    Image.fromarray(np.ones((12, 12), dtype=np.uint8)).save(directory / "SM.png")
    Image.fromarray(np.ones((4, 4), dtype=np.uint16)).save(directory / "LR001.png")
    Image.fromarray(np.ones((4, 4), dtype=np.uint8)).save(directory / "QM001.png")


def test_split_is_reproducible_complete_and_disjoint() -> None:
    ids = [f"imgset{i:04d}" for i in range(12)]
    train, validation = split_scenes(ids, validation_fraction=0.25, seed=13)
    assert (train, validation) == split_scenes(reversed(ids), 0.25, 13)
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(ids)
    assert len(validation) == 3


def test_split_rejects_impossible_parameters() -> None:
    with pytest.raises(ValueError, match="at least two"):
        split_scenes(["one"])
    with pytest.raises(ValueError, match="strictly between"):
        split_scenes(["one", "two"], 1.0)


def test_discovery_and_shape_alignment_checks(tmp_path: Path) -> None:
    write_scene(tmp_path, "imgset0001")
    scenes = discover_scenes(tmp_path, "NIR", "train")
    assert len(scenes) == 1
    assert inspect_scene(scenes[0]) == []


def test_discovery_fails_actionably_when_data_is_absent(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No train/NIR directory"):
        discover_scenes(tmp_path)


def test_prepare_subset_copies_without_touching_source_and_keeps_scenes_disjoint(tmp_path: Path) -> None:
    for index in range(5):
        write_scene(tmp_path / "source", f"imgset{index:04d}")
    source_file = tmp_path / "source/train/NIR/imgset0000/HR.png"
    original = source_file.read_bytes()
    result = prepare_subset(tmp_path / "source", tmp_path / "subset", scene_count=5, seed=5)
    assert set(result["train"]).isdisjoint(result["validation"])
    assert len(result["train"]) + len(result["validation"]) == 5
    assert source_file.read_bytes() == original
    assert len(list((tmp_path / "subset").rglob("HR.png"))) == 5
    with pytest.raises(FileExistsError, match="not empty"):
        prepare_subset(tmp_path / "source", tmp_path / "subset", scene_count=5, seed=5)


def test_prepare_subset_random_selection_is_reproducible(tmp_path: Path) -> None:
    for index in range(12):
        write_scene(tmp_path / "source", f"imgset{index:04d}")
    first = prepare_subset(tmp_path / "source", tmp_path / "first", scene_count=4, seed=21)
    second = prepare_subset(tmp_path / "source", tmp_path / "second", scene_count=4, seed=21)
    assert first == second
    assert len(first["train"]) == 3
    assert len(first["validation"]) == 1


def test_prepare_subset_can_be_limited_to_analyzed_eligible_scenes(tmp_path: Path) -> None:
    for index in range(8):
        write_scene(tmp_path / "source", f"imgset{index:04d}")
    eligible = {f"imgset{index:04d}" for index in (1, 3, 5, 7)}
    result = prepare_subset(
        tmp_path / "source", tmp_path / "subset", scene_count=4, seed=9,
        eligible_scene_ids=eligible,
    )
    assert set(result["train"] + result["validation"]) == eligible


def test_inspection_detects_missing_lr_quality_map(tmp_path: Path) -> None:
    write_scene(tmp_path, "imgset0001")
    (tmp_path / "train/NIR/imgset0001/QM001.png").unlink()
    scene = discover_scenes(tmp_path)[0]
    assert any("missing QM001.png" in error for error in inspect_scene(scene))


def test_safe_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "malicious.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "no")
    with pytest.raises(ValueError, match="unsafe path"):
        safe_extract_zip(archive, tmp_path / "extracted")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extraction_refuses_to_overwrite(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("existing.txt", "new")
    output = tmp_path / "out"
    output.mkdir()
    (output / "existing.txt").write_text("original")
    with pytest.raises(FileExistsError, match="overwrite"):
        safe_extract_zip(archive, output)
    assert (output / "existing.txt").read_text() == "original"
