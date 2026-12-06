"""Display-only figures for Task 006 model comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _gray_panel(values: np.ndarray, low: float, high: float) -> Image.Image:
    scaled = np.clip((np.asarray(values, dtype=np.float64) - low) * (255.0 / (high - low)), 0, 255)
    return Image.fromarray(np.rint(scaled).astype(np.uint8), mode="L").convert("RGB")


def _joint_mask_panel(lr_clear: np.ndarray, hr_clear: np.ndarray) -> Image.Image:
    lr = np.asarray(lr_clear, dtype=bool)
    hr = np.asarray(hr_clear, dtype=bool)
    rgb = np.empty((*lr.shape, 3), dtype=np.uint8)
    rgb[:] = (45, 50, 62)
    rgb[lr & hr] = (56, 170, 105)
    rgb[lr & ~hr] = (238, 165, 65)
    rgb[~lr & hr] = (180, 75, 75)
    return Image.fromarray(rgb, mode="RGB")


def _error_panel(error: np.ndarray, valid: np.ndarray, max_error: float) -> Image.Image:
    strength = np.clip(np.asarray(error, dtype=np.float64) / max(max_error, 1.0), 0, 1)
    red = np.clip(1.7 * strength - 0.15, 0, 1)
    green = np.clip(1.8 - np.abs(2.0 * strength - 0.9) * 1.8, 0, 1)
    blue = np.clip(1.0 - 1.8 * strength, 0, 1)
    rgb = np.rint(np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8)
    rgb[~np.asarray(valid, dtype=bool)] = (35, 40, 52)
    return Image.fromarray(rgb, mode="RGB")


def _notice_panel(text: str, size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGB", size, (229, 233, 239))
    draw = ImageDraw.Draw(panel)
    draw.multiline_text((24, 150), text, fill=(74, 84, 99), spacing=8)
    return panel


def create_task006_comparison(
    scene_id: str,
    lr_frame: str,
    lr: np.ndarray,
    bicubic: np.ndarray,
    pretrained: np.ndarray,
    esrgan: np.ndarray | None,
    hr: np.ndarray,
    lr_mask: np.ndarray,
    projected_lr_mask: np.ndarray,
    hr_mask: np.ndarray,
    valid_mask: np.ndarray,
    metrics: dict[str, dict[str, float]],
    output_path: Path,
    data_range: float = 65535.0,
    synthetic_data: bool = False,
) -> dict[str, Any]:
    """Save actual source/prediction/error panels with display-only stretching."""
    expected = hr.shape
    hr_grid_arrays = [bicubic, pretrained, projected_lr_mask, hr_mask, valid_mask]
    if esrgan is not None:
        hr_grid_arrays.append(esrgan)
    if any(array.shape != expected for array in hr_grid_arrays):
        raise ValueError("all HR-grid arrays and masks must have identical shapes")
    if lr.ndim != 2 or hr.ndim != 2:
        raise ValueError("LR and HR imagery must be single-channel arrays")
    valid = np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        raise ValueError("comparison figure requires at least one valid pixel")
    if np.asarray(lr_mask).shape != lr.shape:
        raise ValueError("LR quality mask must match the LR source image")
    joined = np.concatenate(
        (
            np.asarray(lr)[np.asarray(lr_mask, dtype=bool)].astype(np.float64),
            np.asarray(hr)[np.asarray(hr_mask, dtype=bool)].astype(np.float64),
        )
    )
    low, high = (float(value) for value in np.percentile(joined[np.isfinite(joined)], [2, 98]))
    if high <= low:
        high = low + 1.0
    errors = {
        "bicubic": np.abs(np.asarray(bicubic, dtype=np.float64) - hr),
        "RRDBNet pretrained": np.abs(np.asarray(pretrained, dtype=np.float64) - hr),
    }
    if esrgan is not None:
        errors["ESRGAN-inspired"] = np.abs(np.asarray(esrgan, dtype=np.float64) - hr)
    joined_errors = np.concatenate([value[valid] for value in errors.values()])
    error_scale = max(float(np.percentile(joined_errors, 99)), 1.0)
    size = (370, 370)
    esrgan_prediction_panel = (
        _gray_panel(esrgan, low, high).resize(size, Image.Resampling.LANCZOS)
        if esrgan is not None
        else _notice_panel("Adversarial training\nnot run in Phase 1", size)
    )
    esrgan_error_panel = (
        _error_panel(errors["ESRGAN-inspired"], valid, error_scale).resize(size, Image.Resampling.NEAREST)
        if esrgan is not None
        else _notice_panel("No ESRGAN error map\n(adversarial phase pending)", size)
    )
    panels: list[tuple[str, Image.Image]] = [
        ("LR observation (nearest display enlargement)", _gray_panel(lr, low, high).resize(size, Image.Resampling.NEAREST)),
        ("Bicubic prediction", _gray_panel(bicubic, low, high).resize(size, Image.Resampling.LANCZOS)),
        ("RRDBNet pretrained prediction", _gray_panel(pretrained, low, high).resize(size, Image.Resampling.LANCZOS)),
        (
            "ESRGAN-inspired prediction (details unverified)" if esrgan is not None else "ESRGAN-inspired (not run)",
            esrgan_prediction_panel,
        ),
        ("HR reference imagery", _gray_panel(hr, low, high).resize(size, Image.Resampling.LANCZOS)),
        (
            "Projected LR QM + HR SM (green=both clear)",
            _joint_mask_panel(projected_lr_mask, hr_mask).resize(size, Image.Resampling.NEAREST),
        ),
        ("Bicubic absolute error (display p99 scale)", _error_panel(errors["bicubic"], valid, error_scale).resize(size, Image.Resampling.NEAREST)),
        ("RRDBNet absolute error (display p99 scale)", _error_panel(errors["RRDBNet pretrained"], valid, error_scale).resize(size, Image.Resampling.NEAREST)),
        ("ESRGAN absolute error (display p99 scale)" if esrgan is not None else "ESRGAN error (not run)", esrgan_error_panel),
    ]
    width, height = 1260, 1480
    canvas = Image.new("RGB", (width, height), (246, 248, 251))
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("arial.ttf", 24)
        body_font = ImageFont.truetype("arial.ttf", 15)
        small_font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        title_font = body_font = small_font = ImageFont.load_default()
    title = (
        "SYNTHETIC TEST ARRAYS - NOT SATELLITE DATA"
        if synthetic_data
        else "REAL PROBA-V NIR | Task 006 model comparison"
    )
    draw.text((24, 16), title, font=title_font, fill=(22, 36, 55))
    draw.text((24, 50), f"{scene_id} | {lr_frame} | metric range [0, {data_range:g}] | no prediction clipping", font=body_font, fill=(50, 63, 80))
    draw.text((24, 74), "Learned outputs are generated estimates; generated detail is not verified ground truth.", font=small_font, fill=(50, 63, 80))
    x_positions = (24, 444, 864)
    y_positions = (108, 548, 988)
    for index, (label, panel) in enumerate(panels):
        x, y = x_positions[index % 3], y_positions[index // 3]
        draw.text((x, y), label, font=small_font, fill=(25, 41, 60))
        canvas.paste(panel, (x, y + 22))
    lines = []
    display_names = ["bicubic", "RRDBNet pretrained"]
    if esrgan is not None:
        display_names.append("ESRGAN-inspired")
    for name in display_names:
        row = metrics[name]
        lines.append(f"{name}: PSNR {row['psnr']:.4f} dB | SSIM {row['ssim']:.6f} | MAE {row['mae']:.3f} DN")
    draw.text((24, 1435), " | ".join(lines), font=small_font, fill=(50, 63, 80))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    metadata = {
        "scene_id": scene_id,
        "lr_frame": lr_frame,
        "contains_real_satellite_source": not synthetic_data,
        "synthetic_test_data": synthetic_data,
        "ai_predictions_are_scientifically_verified": False,
        "source_imagery_modified": False,
        "data_range": data_range,
        "display_stretch_dn": [low, high],
        "error_display_scale_valid_pixel_p99_dn": error_scale,
        "valid_pixel_percent": 100.0 * float(valid.mean()),
        "metrics": {
            model_name: {
                key: (float(value) if np.isfinite(value) else None)
                for key, value in model_metrics.items()
            }
            for model_name, model_metrics in metrics.items()
        },
        "registration_note": "Task 004 nominal-grid mask projection; no registration estimation or correction.",
        "panels": [label for label, _ in panels],
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    return metadata
