"""Real-image bicubic baseline evaluation and machine-readable reporting."""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


def evaluate_scene_detailed(scene: Scene, data_range: float) -> tuple[ImageMetrics, dict[str, Any]]:
    """Evaluate one scene and return its metrics and reproducibility metadata.

    The LR quality map is projected to the HR raster with nearest-neighbor
    sampling. This is a nominal 3x grid mapping only; it is not registration.
    The interpolation output is not clipped. ``data_range`` applies only to
    metric constants and input-range validation.
    """
    started = time.perf_counter()
    issues = inspect_scene(scene)
    if issues:
        raise ValueError(f"invalid scene {scene.scene_id}: {'; '.join(issues)}")
    if scene.hr is None or scene.hr_mask is None:
        raise ValueError(f"scene {scene.scene_id} has no HR reference or mask")

    frame = select_lr(scene)
    lr = read_png(frame)
    hr = read_png(scene.hr)
    hr_mask = read_png(scene.hr_mask)
    lr_mask = read_png(scene.lr_mask(frame))
    if hr.shape != (lr.shape[0] * 3, lr.shape[1] * 3):
        raise ValueError(
            f"scene {scene.scene_id} must have an exact 3x HR/LR shape ratio; "
            f"got LR={lr.shape}, HR={hr.shape}"
        )

    for label, array in (("LR", lr), ("HR", hr)):
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contains non-finite values in {scene.scene_id}")
        if (array < 0).any() or (array > data_range).any():
            raise ValueError(f"{label} values fall outside [0, {data_range}] in {scene.scene_id}")

    # No clipping here: DN values above the nominal 14-bit ceiling are retained.
    prediction = bicubic_upsample(lr.astype(np.float32), hr.shape)
    lr_clear = lr_mask == 1
    hr_clear = hr_mask == 1
    projected_lr_clear = nearest_upsample_mask(lr_mask, hr.shape)
    valid = hr_clear & projected_lr_clear
    valid &= np.isfinite(prediction) & np.isfinite(hr)
    metrics = masked_metrics(prediction, hr, valid, data_range)
    difference = prediction[valid].astype(np.float64) - hr[valid].astype(np.float64)
    mse = float(np.mean(np.square(difference)))

    lr_clear_count = int(lr_clear.sum())
    hr_clear_count = int(hr_clear.sum())
    valid_count = int(valid.sum())
    row: dict[str, Any] = {
        "record_type": "scene",
        "scene_id": scene.scene_id,
        "lr_frame": frame.name,
        "lr_height": int(lr.shape[0]),
        "lr_width": int(lr.shape[1]),
        "hr_height": int(hr.shape[0]),
        "hr_width": int(hr.shape[1]),
        "lr_dtype": str(lr.dtype),
        "hr_dtype": str(hr.dtype),
        "lr_min_dn": int(lr.min()),
        "lr_max_dn": int(lr.max()),
        "hr_min_dn": int(hr.min()),
        "hr_max_dn": int(hr.max()),
        "lr_clear_pixels": lr_clear_count,
        "lr_total_pixels": int(lr.size),
        "lr_clear_percent": 100.0 * lr_clear_count / int(lr.size),
        "hr_clear_pixels": hr_clear_count,
        "hr_total_pixels": int(hr.size),
        "hr_clear_percent": 100.0 * hr_clear_count / int(hr.size),
        "valid_pixels": valid_count,
        "total_hr_pixels": int(hr.size),
        "valid_pixel_percent": 100.0 * valid_count / int(hr.size),
        "valid_ssim_windows": metrics.valid_ssim_windows,
        "psnr": metrics.psnr,
        "ssim": metrics.ssim,
        "mae": metrics.mae,
        "mse": mse,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return metrics, row


def evaluate_scene(scene: Scene, data_range: float) -> tuple[ImageMetrics, str]:
    """Evaluate a scene using the stable two-value return used by earlier callers."""
    metrics, row = evaluate_scene_detailed(scene, data_range)
    return metrics, str(row["lr_frame"])


def _aggregate_rows(rows: list[dict[str, Any]], data_range: float) -> dict[str, Any]:
    """Pool pixel-wise errors and valid-window SSIM across evaluated scenes."""
    total_valid = sum(int(row["valid_pixels"]) for row in rows)
    total_hr = sum(int(row["total_hr_pixels"]) for row in rows)
    total_windows = sum(int(row["valid_ssim_windows"]) for row in rows)
    if total_valid == 0 or total_windows == 0:
        raise ValueError("cannot aggregate scenes without valid pixels and SSIM windows")
    pooled_mse = sum(float(row["mse"]) * int(row["valid_pixels"]) for row in rows) / total_valid
    pooled_mae = sum(float(row["mae"]) * int(row["valid_pixels"]) for row in rows) / total_valid
    pooled_ssim = sum(
        float(row["ssim"]) * int(row["valid_ssim_windows"]) for row in rows
    ) / total_windows
    return {
        "record_type": "aggregate_pooled",
        "scene_id": "ALL_EVALUATED_SCENES",
        "lr_frame": "",
        "lr_height": "",
        "lr_width": "",
        "hr_height": "",
        "hr_width": "",
        "lr_dtype": "",
        "hr_dtype": "",
        "lr_min_dn": "",
        "lr_max_dn": "",
        "hr_min_dn": "",
        "hr_max_dn": "",
        "lr_clear_pixels": "",
        "lr_total_pixels": "",
        "lr_clear_percent": "",
        "hr_clear_pixels": "",
        "hr_total_pixels": "",
        "hr_clear_percent": "",
        "valid_pixels": total_valid,
        "total_hr_pixels": total_hr,
        "valid_pixel_percent": 100.0 * total_valid / total_hr,
        "valid_ssim_windows": total_windows,
        "psnr": math.inf if pooled_mse == 0 else 10.0 * math.log10(data_range**2 / pooled_mse),
        "ssim": pooled_ssim,
        "mae": pooled_mae,
        "mse": pooled_mse,
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in rows),
    }


def _json_safe_row(row: dict[str, Any]) -> dict[str, Any]:
    """Represent infinite PSNR as JSON null while preserving its CSV/Markdown meaning."""
    safe = dict(row)
    for key, value in safe.items():
        if isinstance(value, float) and not math.isfinite(value):
            safe[key] = None
    return safe


def write_reports(
    rows: list[dict[str, Any]],
    report_dir: Path,
    split: str,
    band: str,
    data_range: float,
    evaluation_seconds: float,
    visualizations: list[str] | None = None,
    visualization_seconds: float = 0.0,
) -> None:
    """Write per-scene and pooled real-image results to CSV, JSON, and Markdown."""
    if not rows:
        raise ValueError("no scene rows were supplied for reporting")
    report_dir.mkdir(parents=True, exist_ok=True)
    aggregate = _aggregate_rows(rows, data_range)
    records = rows + [aggregate]
    stem = f"probav_{band.lower()}_bicubic_{split}"
    fields = list(rows[0])
    with (report_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset": "ESA PROBA-V Super-Resolution training partition",
        "split": split,
        "band": band,
        "scene_count": len(rows),
        "scene_results": [_json_safe_row(row) for row in rows],
        "aggregate_pooled": _json_safe_row(aggregate),
        "evaluation_protocol": {
            "baseline": "single LR observation selected by highest clear-pixel count in its QM mask",
            "selection_tie_break": "lexicographically smallest LR filename",
            "interpolation": "Pillow bicubic, exact 3x output shape, float32 output, no clipping",
            "data_range": data_range,
            "data_range_rationale": "fixed full uint16 code range; not estimated from validation scenes",
            "valid_pixels": "HR SM clear pixels AND nearest-neighbor projected selected LR QM clear pixels",
            "ssim": "7x7 population-moment windows; include only windows fully inside the valid mask",
            "aggregate": "PSNR from pooled pixel MSE; MAE weighted by valid pixel count; SSIM weighted by valid window count",
            "alignment": "direct raster-grid comparison; no registration estimation or correction; nominal 3x mask projection does not establish geospatial registration",
            "validation_tuning": "no parameters selected using validation metrics",
        },
        "evaluation_elapsed_seconds": evaluation_seconds,
        "visualization_elapsed_seconds": visualization_seconds,
        "visualizations": visualizations or [],
        "synthetic_data": False,
        "psnr_note": "JSON null denotes infinite PSNR for an exact match.",
    }
    (report_dir / f"{stem}.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )

    table = [
        f"# PROBA-V {band} bicubic baseline ({split})",
        "",
        f"Evaluated {len(rows)} real PROBA-V scenes. This report contains no synthetic test scores.",
        f"Metric range: [0, {data_range:g}] (fixed full uint16 code range; validation-scene maximum was not used).",
        "Validity: HR clear SM mask intersected with nearest-neighbor projected selected-LR QM mask.",
        "SSIM averages 7x7 windows only when every pixel in the window is valid.",
        "No registration correction was applied. Raster-grid comparison and nominal mask projection do not prove LR/HR geospatial alignment.",
        "The bicubic output is not clipped; display-only stretching in comparison images does not affect these metrics.",
        "",
        "| Result | Scene | LR frame | PSNR (dB) | SSIM | MAE (DN) | Valid pixels | Coverage |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        psnr_value = float(row["psnr"])
        psnr_text = "∞" if math.isinf(psnr_value) else f"{psnr_value:.6f}"
        table.append(
            f"| {row['record_type']} | {row['scene_id']} | {row['lr_frame']} | {psnr_text} | "
            f"{float(row['ssim']):.6f} | {float(row['mae']):.6f} | {row['valid_pixels']} | "
            f"{float(row['valid_pixel_percent']):.4f}% |"
        )
    table.extend(
        [
            "",
            f"Metric computation time: {evaluation_seconds:.6f} s; comparison rendering time: {visualization_seconds:.6f} s.",
            "",
            "Aggregate PSNR is computed from pooled valid-pixel MSE. Aggregate SSIM is weighted by the number of fully valid windows.",
        ]
    )
    (report_dir / f"{stem}.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def evaluate_dataset(
    data_root: Path,
    report_dir: Path,
    split: str,
    band: str,
    data_range: float,
    scene_ids: list[str] | None = None,
    comparison_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate labeled scenes, optionally render comparisons, and write reports."""
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")
    scenes = discover_scenes(data_root, band, split)
    if scene_ids is not None:
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("scene_ids must not contain duplicates")
        by_id = {scene.scene_id: scene for scene in scenes}
        missing = [scene_id for scene_id in scene_ids if scene_id not in by_id]
        if missing:
            raise FileNotFoundError(f"requested {split} scene(s) were not found: {', '.join(missing)}")
        scenes = [by_id[scene_id] for scene_id in scene_ids]
    if not scenes:
        raise ValueError("no scenes were found for evaluation")

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for scene in scenes:
        _, row = evaluate_scene_detailed(scene, data_range)
        rows.append(row)
    evaluation_seconds = time.perf_counter() - started

    visualization_paths: list[str] = []
    visualization_seconds = 0.0
    if comparison_dir is not None:
        from satvision_ai.visualization import create_baseline_comparison

        visual_started = time.perf_counter()
        row_by_id = {str(row["scene_id"]): row for row in rows}
        for scene in scenes:
            output_path = comparison_dir / f"probav_{band.lower()}_{scene.scene_id}_bicubic_comparison.png"
            create_baseline_comparison(
                scene,
                output_path,
                data_range,
                row_by_id[scene.scene_id],
            )
            visualization_paths.append(str(output_path))
        visualization_seconds = time.perf_counter() - visual_started

    write_reports(
        rows,
        report_dir,
        split,
        band.upper(),
        data_range,
        evaluation_seconds,
        visualization_paths,
        visualization_seconds,
    )
    return rows
