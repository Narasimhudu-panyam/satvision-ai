"""Analysis helper tests use generated PNGs and are not satellite-data reports."""

import numpy as np
from PIL import Image

from satvision_ai.dataset_analysis import analyze_dataset, write_analysis_reports


def _write(path, values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values).save(path)


def test_analysis_reports_source_encoding_and_clear_pixel_statistics(tmp_path) -> None:
    root = tmp_path / "archive"
    scene = root / "train" / "NIR" / "imgset0001"
    hr = np.full((384, 384), 1234, dtype=np.uint16)
    lr = np.full((128, 128), 321, dtype=np.uint16)
    sm = np.ones((384, 384), dtype=np.uint8)
    qm = np.ones((128, 128), dtype=np.uint8)
    _write(scene / "HR.png", hr)
    _write(scene / "SM.png", sm)
    _write(scene / "LR001.png", lr)
    _write(scene / "QM001.png", qm)

    report = analyze_dataset(root, synthetic_data=True)
    assert report["summary"]["train/NIR"]["scene_count"] == 1
    assert report["summary"]["train/NIR"]["eligible_labeled_scene_count"] == 1
    assert report["scenes"][0]["lr_observation_count"] == 1
    assert report["pixel_statistics"]["HR"]["clear"]["mean"] == 1234
    assert report["pixel_statistics"]["LR"]["clear"]["mean"] == 321
    assert report["scenes"][0]["files"]["train/NIR/imgset0001/HR.png"]["png_bit_depth"] == 16

    paths = write_analysis_reports(report, tmp_path / "reports")
    assert all(path.is_file() for path in paths)
    assert "Synthetic test data only; not actual PROBA-V statistics." in paths[2].read_text(encoding="utf-8")


def test_valid_uint16_values_above_nominal_14_bit_range_are_reported_not_excluded(tmp_path) -> None:
    root = tmp_path / "archive"
    scene = root / "train" / "NIR" / "imgset0002"
    _write(scene / "HR.png", np.full((384, 384), 20000, dtype=np.uint16))
    _write(scene / "SM.png", np.ones((384, 384), dtype=np.uint8))
    _write(scene / "LR001.png", np.full((128, 128), 22000, dtype=np.uint16))
    _write(scene / "QM001.png", np.ones((128, 128), dtype=np.uint8))

    report = analyze_dataset(root, synthetic_data=True)
    measured = report["scenes"][0]
    assert measured["eligible_for_labeled_sr"] is True
    assert measured["issues"] == []
    assert measured["range_warnings"]
    assert report["pixel_statistics"]["HR"]["clear"]["max"] == 20000
    assert report["pixel_statistics"]["LR"]["clear"]["max"] == 22000
