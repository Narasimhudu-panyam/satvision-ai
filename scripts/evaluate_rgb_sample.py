"""Evaluate Real-ESRGAN RGB against bicubic on an explicitly synthetic Landsat sample."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from satvision_ai.rgb_inference import (
    MODEL_NAME,
    load_realesrgan_rgb,
    read_rgb_image,
    sha256_file,
    upscale_rgb_array,
)
from satvision_ai.rgb_metrics import rgb_metrics


def _error_map(prediction: np.ndarray, reference: np.ndarray) -> Image.Image:
    error = np.abs(prediction.astype(np.float32) - reference.astype(np.float32)).mean(axis=2)
    maximum = max(float(np.percentile(error, 99)), 1.0)
    normalized = np.clip(error * 255.0 / maximum, 0, 255).astype(np.uint8)
    color = np.zeros((*normalized.shape, 3), dtype=np.uint8)
    color[..., 0] = normalized
    color[..., 1] = np.minimum(normalized * 2, 255)
    color[..., 2] = 35
    return Image.fromarray(color, mode="RGB")


def _comparison_figure(
    reference: np.ndarray,
    low_resolution: np.ndarray,
    bicubic: np.ndarray,
    learned: np.ndarray,
    output_path: Path,
) -> None:
    height, width = reference.shape[:2]
    scale = min(400 / width, 480 / height, 1.0)
    panel_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    low_preview = Image.fromarray(low_resolution, "RGB").resize((width, height), Image.Resampling.NEAREST)
    panels = [
        ("Reference: Landsat 9 display image", Image.fromarray(reference, "RGB")),
        ("Synthetic LR preview (nearest enlarged)", low_preview),
        ("Bicubic x4 baseline", Image.fromarray(bicubic, "RGB")),
        ("Real-ESRGAN x4 estimate", Image.fromarray(learned, "RGB")),
        ("Absolute error: bicubic (p99 display)", _error_map(bicubic, reference)),
        ("Absolute error: model (p99 display)", _error_map(learned, reference)),
    ]
    gap = 24
    label_height = 34
    _, panel_height = panel_size
    canvas = Image.new(
        "RGB",
        (gap * 3 + 400 * 2, 88 + gap * 4 + (panel_height + label_height) * 3),
        (247, 249, 252),
    )
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("arial.ttf", 22)
        label_font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        title_font = label_font = ImageFont.load_default()
    draw.text((gap, 12), "SYNTHETIC 4x RGB TEST — NOT A SENSOR-MATCHED PAIR", font=title_font, fill=(20, 38, 57))
    draw.text(
        (gap, 46),
        "Public-domain Landsat 9 display JPEG; not calibrated reflectance or HR ground truth.",
        fill=(45, 58, 74),
    )
    for index, (label, panel) in enumerate(panels):
        row, column = divmod(index, 2)
        x = gap + column * (400 + gap)
        y = 80 + row * (panel_height + label_height + gap)
        draw.text((x, y), label, font=label_font, fill=(25, 42, 60))
        canvas.paste(panel.resize(panel_size, Image.Resampling.LANCZOS), (x, y + label_height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def _metric_rows(model_name: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for scope, values in [("pooled_rgb", metrics["pooled"]), *metrics["channels"].items()]:
        rows.append(
            {
                "model": model_name,
                "scope": scope,
                "psnr_db": values["psnr_db"],
                "ssim": values["ssim"],
                "mae_8bit": values["mae"],
                "valid_pixels": metrics["valid_pixels"],
                "data_range": metrics["data_range"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        type=Path,
        default=ROOT / "data/external/task006b/landsat9_poppies_rgb.jpg",
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints/realesrgan/realesr-general-x4v3.pth")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/generated/task006b_rgb")
    parser.add_argument("--visualization-dir", type=Path, default=ROOT / "reports/visualizations/task006b")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"), default="auto")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--tile-pad", type=int, default=34)
    args = parser.parse_args()
    manifest_path = ROOT / "data/manifests/task006b_landsat9_poppies.json"
    metrics_json = args.output_dir / "task006b_rgb_synthetic_metrics.json"
    metrics_csv = args.output_dir / "task006b_rgb_synthetic_metrics.csv"
    metrics_md = args.output_dir / "task006b_rgb_synthetic_metrics.md"
    figure_path = args.visualization_dir / "landsat9_poppies_synthetic_x4.png"
    low_path = args.output_dir / "landsat9_poppies_synthetic_lr.png"
    bicubic_path = args.output_dir / "landsat9_poppies_bicubic_x4.png"
    learned_path = args.output_dir / "landsat9_poppies_realesrgan_x4.png"
    for path in (metrics_json, metrics_csv, metrics_md, figure_path, low_path, bicubic_path, learned_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing evaluation output: {path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"sample provenance manifest not found: {manifest_path}")

    source = read_rgb_image(args.sample)
    reference = source.rgb
    height, width = reference.shape[:2]
    low_height, low_width = height // 4, width // 4
    if low_height < 7 or low_width < 7 or low_height * 4 != height or low_width * 4 != width:
        raise ValueError("sample dimensions must be divisible by 4 and at least 28x28")
    low_started = time.perf_counter()
    low_image = Image.fromarray(reference, "RGB").resize((low_width, low_height), Image.Resampling.BICUBIC)
    low_resolution = np.asarray(low_image, dtype=np.uint8).copy()
    low_seconds = time.perf_counter() - low_started

    bicubic_started = time.perf_counter()
    bicubic = np.asarray(
        low_image.resize((width, height), Image.Resampling.BICUBIC), dtype=np.uint8
    ).copy()
    bicubic_seconds = time.perf_counter() - bicubic_started

    load_started = time.perf_counter()
    model = load_realesrgan_rgb(args.weights)
    model_load_seconds = time.perf_counter() - load_started
    learned, inference_stats = upscale_rgb_array(
        low_resolution,
        model,
        device=args.device,
        tile_size=args.tile_size,
        tile_pad=args.tile_pad,
    )
    if learned.shape != reference.shape:
        raise RuntimeError(f"model output {learned.shape} does not align with reference {reference.shape}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(low_resolution, "RGB").save(low_path, format="PNG", optimize=True)
    Image.fromarray(bicubic, "RGB").save(bicubic_path, format="PNG", optimize=True)
    Image.fromarray(learned, "RGB").save(learned_path, format="PNG", optimize=True)
    reference_metrics = rgb_metrics(bicubic, reference, data_range=255.0)
    learned_metrics = rgb_metrics(learned, reference, data_range=255.0)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    _comparison_figure(reference, low_resolution, bicubic, learned, figure_path)

    provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = {
        "evaluation_kind": "synthetic_degradation_rgb_only",
        "scientific_satellite_validation": False,
        "source_sample": str(args.sample),
        "source_sha256": sha256_file(args.sample),
        "provenance": provenance,
        "reference_dimensions_hwc": list(reference.shape),
        "synthetic_lr_dimensions_hwc": list(low_resolution.shape),
        "degradation": (
            f"Pillow bicubic resize from {height}x{width} to {low_height}x{low_width}; "
            "no sensor PSF/noise model"
        ),
        "reconstruction": "x4 bicubic or official Real-ESRGAN general-x4v3 estimate",
        "data_range": 255,
        "models": {
            "bicubic": {
                "metrics": reference_metrics,
                "resize_seconds": bicubic_seconds,
                "output_path": str(bicubic_path),
            },
            MODEL_NAME: {
                "metrics": learned_metrics,
                "model_load_seconds": model_load_seconds,
                "inference_stats": inference_stats.__dict__,
                "weights_path": str(args.weights),
                "weights_sha256": sha256_file(args.weights),
                "output_path": str(learned_path),
            },
        },
        "synthetic_lr_generation_seconds": low_seconds,
        "comparison_figure": str(figure_path),
        "interpretation": (
            "The source is a public-domain, display-stretched Landsat 9 natural-color JPEG. "
            "LR was synthetically downsampled from this same display image. These scores measure "
            "reconstruction on this synthetic image only; they are not genuine sensor-paired "
            "satellite SR results and do not establish scientific enhancement accuracy."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    rows = _metric_rows("bicubic", reference_metrics) + _metric_rows(MODEL_NAME, learned_metrics)
    with metrics_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Task 006B RGB synthetic evaluation",
        "",
        (
            "> **Synthetic experiment only.** This is not a genuine sensor-matched LR/HR satellite pair, "
            "and the metrics do not establish scientific enhancement accuracy."
        ),
        "",
        f"Source: {provenance['title']} ({reference.shape[1]}x{reference.shape[0]} display RGB).",
        f"Synthetic LR: Pillow bicubic resize to {low_height}x{low_width}; fixed metric range: 255.",
        f"Model: {MODEL_NAME} (native x4), weights SHA-256 `{sha256_file(args.weights)}`.",
        "",
        "| Method | PSNR (dB) | SSIM | MAE (8-bit) |",
        "|---|---:|---:|---:|",
    ]
    for method, metrics in (("Bicubic x4", reference_metrics), ("Real-ESRGAN x4v3", learned_metrics)):
        pooled = metrics["pooled"]
        lines.append(
            f"| {method} | {pooled['psnr_db']:.6f} | {pooled['ssim']:.6f} | {pooled['mae']:.6f} |"
        )
    lines.extend(
        [
            "",
            (
                f"Inference time: {inference_stats.elapsed_seconds:.4f} s on `{inference_stats.device}`; "
                f"tile size {inference_stats.tile_size}, halo {inference_stats.tile_pad}."
            ),
            (
                f"Peak CUDA allocator: allocated={inference_stats.peak_cuda_allocated_bytes}, "
                f"reserved={inference_stats.peak_cuda_reserved_bytes} bytes; "
                f"OOM retries={inference_stats.oom_retries}; CPU fallback={inference_stats.cpu_fallback}."
            ),
            (
                f"Model load time: {model_load_seconds:.4f} s; "
                f"bicubic resize time: {bicubic_seconds:.4f} s."
            ),
            "",
            (
                "Per-channel values are in the accompanying CSV/JSON. The JPEG is an already stretched "
                "visual product, not calibrated Landsat reflectance; LR degradation is synthetic and "
                "contains no sensor modulation transfer function, noise, atmosphere, or co-registration effects."
            ),
            "",
            f"Comparison: `{figure_path}`. Actual model output: `{learned_path}`.",
        ]
    )
    metrics_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
