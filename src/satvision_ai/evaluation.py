"""Real-image bicubic baseline evaluation and machine-readable reporting."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from satvision_ai.interpolation import bicubic_upsample, nearest_upsample_mask
from satvision_ai.metrics import ImageMetrics, masked_metrics
from satvision_ai.probav import Scene, discover_scenes, inspect_scene


def read_png(path: Path) -> np.ndarray:
    """Load a single-channel PNG without scaling its stored numeric range."""
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"expected a grayscale PNG at {path}, got shape {array.shape}")
    return array

def select_lr(scene: Scene) -> Path:
    """Select the LR observation with the most clear pixels; sorted order breaks ties."""
    if not scene.lr_frames:
        raise ValueError(f"scene {scene.scene_id} has no LR frames")
    ranked: list[tuple[int, str, Path]] = []
    for frame in scene.lr_frames:
        mask_path = scene.lr_mask(frame)
        if not mask_path.is_file():
            raise FileNotFoundError(f"missing quality mask {mask_path}")
        mask = read_png(mask_path)
        ranked.append((int(np.count_nonzero(mask == 1)), frame.name, frame))
    return min(ranked, key=lambda item: (-item[0], item[1]))[2]


def evaluate_scene(scene: Scene, data_range: float) -> tuple[ImageMetrics, str]:
    """Evaluate a single-LR bicubic prediction against one labeled scene."""
    issues = inspect_scene(scene)
    if issues:
        raise ValueError(f"invalid scene {scene.scene_id}: {'; '.join(issues)}")
    assert scene.hr is not None and scene.hr_mask is not None
    frame = select_lr(scene)
    lr = read_png(frame).astype(np.float32)
    hr = read_png(scene.hr).astype(np.float32)
    hr_mask = read_png(scene.hr_mask)
    lr_mask = read_png(scene.lr_mask(frame))
    for label, array in (("LR", lr), ("HR", hr)):
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contains non-finite values in {scene.scene_id}")
        if (array < 0).any() or (array > data_range).any():
            raise ValueError(f"{label} values fall outside [0, {data_range}] in {scene.scene_id}")
    prediction = bicubic_upsample(lr, hr.shape, data_range=data_range)
    valid = (hr_mask == 1) & nearest_upsample_mask(lr_mask, hr.shape)
    valid &= np.isfinite(prediction) & np.isfinite(hr)
    result = masked_metrics(prediction, hr, valid, data_range)
    return result, frame.name


def write_reports(rows: list[dict[str, object]], report_dir: Path, split: str, band: str, data_range: float) -> None:
    """Write CSV, JSON, and Markdown for completed real-image evaluations."""
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = f"probav_{band.lower()}_bicubic_{split}"
    serializable = []
    for row in rows:
        data = dict(row)
        if isinstance(data.get("psnr"), float) and not np.isfinite(data["psnr"]):
            data["psnr"] = None
        serializable.append(data)
    with (report_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset": "ESA PROBA-V Super-Resolution training partition",
        "split": split,
        "band": band,
        "baseline": "single best-clear-pixel LR frame, bicubic interpolation",
        "data_range": data_range,
        "metric_scope": "HR clear mask intersected with nearest-upsampled selected LR quality mask",
        "alignment_note": "Direct raster-grid comparison; no registration correction; PROBA-V LR scenes may be shifted.",
        "synthetic_data": False,
        "scene_count": len(rows),
        "results": serializable,
        "psnr_note": "JSON null denotes a perfect match (infinite PSNR).",
    }
    (report_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    table = [
        f"# PROBA-V {band} bicubic baseline ({split})",
        "",
        f"Evaluated scenes: {len(rows)}. Input was read from the real PROBA-V archive; these are not synthetic test results.",
        f"Data range: [0, {data_range}]. Validity: HR clear mask intersected with nearest-upsampled LR quality mask.",
        "Single LR observation only. No image registration was performed; raster-grid alignment is not guaranteed.",
        "",
        "| Scene | LR frame | PSNR (dB) | SSIM | MAE | Valid pixels |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        psnr = "∞" if not np.isfinite(float(row["psnr"])) else f"{float(row['psnr']):.6f}"
        table.append(
            f"| {row['scene_id']} | {row['lr_frame']} | {psnr} | {float(row['ssim']):.6f} | "
            f"{float(row['mae']):.6f} | {row['valid_pixels']} |"
        )
    (report_dir / f"{stem}.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def evaluate_dataset(data_root: Path, report_dir: Path, split: str, band: str, data_range: float) -> list[dict[str, object]]:
    """Evaluate all structurally valid labeled scenes in a split."""
    scenes = discover_scenes(data_root, band, split)
    rows: list[dict[str, object]] = []
    for scene in scenes:
        metrics, lr_name = evaluate_scene(scene, data_range)
        rows.append({"scene_id": scene.scene_id, "lr_frame": lr_name, **asdict(metrics)})
    if not rows:
        raise ValueError("no scenes were evaluated")
    write_reports(rows, report_dir, split, band.upper(), data_range)
    return rows
