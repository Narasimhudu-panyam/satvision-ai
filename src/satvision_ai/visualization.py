"""Create display-only samples from original PROBA-V scenes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from satvision_ai.evaluation import read_png, select_lr
from satvision_ai.probav import Scene


def _stretched_grayscale(image: np.ndarray, valid_mask: np.ndarray) -> tuple[Image.Image, dict[str, float]]:
    values = np.asarray(image, dtype=np.float64)
    selected = values[np.asarray(valid_mask, dtype=bool)]
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        selected = values[np.isfinite(values)]
    if selected.size == 0:
        raise ValueError("cannot visualize an image without finite pixels")
    low, high = (float(value) for value in np.percentile(selected, [2, 98]))
    if high <= low:
        high = low + 1.0
    display = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    return Image.fromarray(display, mode="L").convert("RGB"), {"p02": low, "p98": high}


def _mask_rgb(mask: np.ndarray) -> Image.Image:
    clear = np.asarray(mask) == 1
    rgb = np.zeros((*clear.shape, 3), dtype=np.uint8)
    rgb[clear] = (55, 170, 105)
    rgb[~clear] = (48, 53, 64)
    return Image.fromarray(rgb, mode="RGB")


def _histogram_panel(hr: np.ndarray, hr_mask: np.ndarray, lr: np.ndarray, lr_mask: np.ndarray, width: int, height: int) -> Image.Image:
    panel = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((8, 8), "Normalized pixel intensity histogram (mask value 1 only)", fill=(20, 30, 45))
    x0, y0, x1, y1 = 50, 38, width - 20, height - 40
    draw.line((x0, y1, x1, y1), fill=(55, 65, 80), width=2)
    draw.line((x0, y0, x0, y1), fill=(55, 65, 80), width=2)
    bins = np.linspace(0, 65535, 129)
    hr_values = np.asarray(hr)[np.asarray(hr_mask) == 1]
    lr_values = np.asarray(lr)[np.asarray(lr_mask) == 1]
    hr_hist, _ = np.histogram(hr_values, bins=bins)
    lr_hist, _ = np.histogram(lr_values, bins=bins)
    hr_frequency = hr_hist / max(int(hr_values.size), 1)
    lr_frequency = lr_hist / max(int(lr_values.size), 1)
    maximum = max(float(hr_frequency.max(initial=0)), float(lr_frequency.max(initial=0)), 1e-12)

    def draw_series(hist: np.ndarray, color: tuple[int, int, int]) -> None:
        points = []
        for index, count in enumerate(hist):
            x = x0 + index * (x1 - x0) / max(len(hist) - 1, 1)
            y = y1 - int((count / maximum) * (y1 - y0))
            points.append((int(x), y))
        draw.line(points, fill=color, width=2)

    draw_series(hr_frequency, (125, 70, 190))
    draw_series(lr_frequency, (15, 145, 175))
    draw.text((x0, y1 + 8), "0", fill=(55, 65, 80))
    draw.text((x1 - 50, y1 + 8), "65535 DN", fill=(55, 65, 80))
    draw.line((width - 290, 12, width - 260, 12), fill=(125, 70, 190), width=3)
    draw.text((width - 252, 5), "HR reference", fill=(20, 30, 45))
    draw.line((width - 142, 12, width - 112, 12), fill=(15, 145, 175), width=3)
    draw.text((width - 104, 5), "LR frame", fill=(20, 30, 45))
    return panel


def create_scene_visualization(
    scene: Scene, output_path: Path, synthetic_data: bool = False
) -> dict[str, Any]:
    """Save a clearly labeled contact sheet; source PNGs are read-only."""
    if scene.hr is None or scene.hr_mask is None:
        raise ValueError(f"scene {scene.scene_id} has no labeled HR reference and mask")
    frame = select_lr(scene)
    lr = read_png(frame)
    lr_mask_path = scene.lr_mask(frame)
    lr_mask = read_png(lr_mask_path)
    hr = read_png(scene.hr)
    hr_mask = read_png(scene.hr_mask)
    if hr.shape != hr_mask.shape or lr.shape != lr_mask.shape:
        raise ValueError(f"scene {scene.scene_id} image/mask dimensions do not match")
    if hr.shape != (384, 384) or lr.shape != (128, 128):
        raise ValueError(f"scene {scene.scene_id} has unexpected dimensions HR={hr.shape}, LR={lr.shape}")

    lr_display, lr_stretch = _stretched_grayscale(lr, lr_mask == 1)
    hr_display, hr_stretch = _stretched_grayscale(hr, hr_mask == 1)
    view_size = 440
    lr_display = lr_display.resize((view_size, view_size), Image.Resampling.NEAREST)
    lr_mask_display = _mask_rgb(lr_mask).resize((view_size, view_size), Image.Resampling.NEAREST)
    hr_display = hr_display.resize((view_size, view_size), Image.Resampling.NEAREST)
    hr_mask_display = _mask_rgb(hr_mask).resize((view_size, view_size), Image.Resampling.NEAREST)

    width, height = 1060, 1440
    canvas = Image.new("RGB", (width, height), (246, 248, 251))
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("arial.ttf", 28)
        body_font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
    title = (
        "SYNTHETIC TEST ARRAYS • NOT SATELLITE DATA"
        if synthetic_data
        else "PROBA-V real satellite imagery • display visualization only"
    )
    draw.text((36, 20), title, font=title_font, fill=(22, 36, 55))
    draw.text((36, 60), f"Scene {scene.scene_id} | NIR | selected LR: {frame.name} | no model prediction", font=body_font, fill=(50, 63, 80))
    draw.text((36, 87), "LR enlarged with nearest-neighbor for viewing only; raw source PNG files remain unchanged.", font=body_font, fill=(50, 63, 80))

    panels = [
        ("LR observation · display stretch", lr_display, (36, 130)),
        ("LR quality mask · green = clear; dark = masked", lr_mask_display, (556, 130)),
        ("HR reference · display stretch", hr_display, (36, 650)),
        ("HR status mask · green = clear; dark = masked", hr_mask_display, (556, 650)),
    ]
    for label, image, (x, y) in panels:
        draw.text((x, y), label, font=body_font, fill=(25, 41, 60))
        canvas.paste(image, (x, y + 30))
    histogram = _histogram_panel(hr, hr_mask, lr, lr_mask, width - 72, 270)
    draw.text((36, 1120), "Histogram uses raw integer values; each curve is normalized by clear-pixel count.", font=body_font, fill=(50, 63, 80))
    canvas.paste(histogram, (36, 1150))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)

    def raw_info(path: Path, array: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        clear = np.asarray(mask) == 1
        values = np.asarray(array)[clear]
        with Image.open(path) as source_image:
            source_mode = source_image.mode
        return {
            "shape": list(array.shape),
            "dtype_after_decode": str(array.dtype),
            "pillow_source_mode": source_mode,
            "clear_pixel_count": int(clear.sum()),
            "total_pixel_count": int(array.size),
            "clear_pixel_percent": 100.0 * float(clear.mean()),
            "clear_value_min": int(values.min()) if values.size else None,
            "clear_value_max": int(values.max()) if values.size else None,
        }

    metadata = {
        "scene_id": scene.scene_id,
        "band": "NIR",
        "visualization_only": True,
        "synthetic_test_data": synthetic_data,
        "contains_model_prediction": False,
        "source_data_preserved": True,
        "lr_source_file": frame.name,
        "lr_display_operation": "nearest-neighbor enlargement and per-image 2nd/98th percentile display stretch",
        "hr_display_operation": "per-image 2nd/98th percentile display stretch",
        "histogram": "normalized frequency from raw uint16 values in [0, 65535], HR and LR clear-mask pixels only",
        "lr_display_percentiles": lr_stretch,
        "hr_display_percentiles": hr_stretch,
        "lr": raw_info(frame, lr, lr_mask),
        "hr_reference": raw_info(scene.hr, hr, hr_mask),
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
