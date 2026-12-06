"""Run a synthetic RGB robustness set against the official x4 model and bicubic."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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


def _crop_x4(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Center-crop to dimensions divisible by four and report all removed borders."""
    height, width = rgb.shape[:2]
    target_h, target_w = height // 4 * 4, width // 4 * 4
    if min(target_h, target_w) < 28:
        raise ValueError(f"sample is too small for x4 evaluation: {width}x{height}")
    top = (height - target_h) // 2
    left = (width - target_w) // 2
    bottom = height - target_h - top
    right = width - target_w - left
    return rgb[top : height - bottom if bottom else height, left : width - right if right else width], {
        "top": top,
        "bottom": bottom,
        "left": left,
        "right": right,
    }


def _error_heatmap(prediction: np.ndarray, reference: np.ndarray) -> Image.Image:
    error = np.abs(prediction.astype(np.float32) - reference.astype(np.float32)).mean(axis=2)
    scale = max(float(np.percentile(error, 99)), 1.0)
    level = np.clip(error * (255.0 / scale), 0, 255).astype(np.uint8)
    rgb = np.zeros((*level.shape, 3), dtype=np.uint8)
    rgb[..., 0] = level
    rgb[..., 1] = np.minimum(level.astype(np.uint16) * 2, 255).astype(np.uint8)
    rgb[..., 2] = 24
    return Image.fromarray(rgb, "RGB")


def _save_comparison(
    reference: np.ndarray,
    low: np.ndarray,
    bicubic: np.ndarray,
    learned: np.ndarray,
    title: str,
    destination: Path,
) -> None:
    height, width = reference.shape[:2]
    scale = min(460 / width, 380 / height, 1.0)
    preview_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    low_preview = Image.fromarray(low, "RGB").resize((width, height), Image.Resampling.NEAREST)
    panels = [
        ("Source reference: display image, not HR truth", Image.fromarray(reference, "RGB")),
        ("Synthetic LR x4, nearest enlarged", low_preview),
        ("Bicubic x4", Image.fromarray(bicubic, "RGB")),
        ("Real-ESRGAN x4 GPU estimate", Image.fromarray(learned, "RGB")),
        ("Absolute error: bicubic (p99 display scale)", _error_heatmap(bicubic, reference)),
        ("Absolute error: model (p99 display scale)", _error_heatmap(learned, reference)),
    ]
    gap, panel_width, label_height, title_height = 20, 460, 28, 94
    panel_height = preview_size[1]
    canvas = Image.new(
        "RGB",
        (gap * 3 + panel_width * 2, title_height + gap * 4 + (panel_height + label_height) * 3),
        (248, 250, 252),
    )
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("arial.ttf", 20)
        label_font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        title_font = label_font = ImageFont.load_default()
    draw.text((gap, 8), title, font=title_font, fill=(24, 43, 61))
    draw.text((gap, 36), "SYNTHETIC x4 — NO SENSOR-PAIRED REFERENCE", font=label_font, fill=(30, 48, 66))
    draw.text((gap, 58), "Visual error maps use a per-panel 99th-percentile scale.", fill=(45, 58, 74))
    for index, (label, panel) in enumerate(panels):
        row, column = divmod(index, 2)
        x = gap + column * (panel_width + gap)
        y = title_height + row * (panel_height + label_height + gap)
        draw.text((x, y), label, font=label_font, fill=(25, 42, 60))
        canvas.paste(panel.resize(preview_size, Image.Resampling.LANCZOS), (x, y + label_height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="PNG", optimize=True)


def _aggregate(metrics_by_sample: list[dict[str, Any]]) -> dict[str, float | int]:
    """Combine pixel metrics by valid channel samples and SSIM by valid windows."""
    count = sum(int(item["valid_channel_samples"]) for item in metrics_by_sample)
    if count == 0:
        raise ValueError("cannot aggregate metrics without valid channel samples")
    mse_sum = 0.0
    mae_sum = 0.0
    ssim_sum = 0.0
    window_count = 0
    for item in metrics_by_sample:
        n = int(item["valid_channel_samples"])
        psnr = float(item["pooled"]["psnr_db"])
        mse = 0.0 if math.isinf(psnr) else 255.0**2 * 10.0 ** (-psnr / 10.0)
        mse_sum += mse * n
        mae_sum += float(item["pooled"]["mae"]) * n
        windows = int(item["valid_ssim_windows_per_channel"]) * 3
        ssim_sum += float(item["pooled"]["ssim"]) * windows
        window_count += windows
    mse = mse_sum / count
    return {
        "data_range": 255.0,
        "valid_channel_samples": count,
        "valid_ssim_windows": window_count,
        "psnr_db": math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse),
        "ssim": ssim_sum / window_count if window_count else math.nan,
        "mae": mae_sum / count,
    }


def _tile_agreement(
    tile_a: np.ndarray,
    tile_b: np.ndarray,
    input_shape: tuple[int, int],
    tile_a_size: int,
    tile_b_size: int,
    scale: int = 4,
) -> dict[str, float | int]:
    """Compare overlapping-tile outputs globally, at tile seams, and at outer edges."""
    if tile_a.shape != tile_b.shape:
        raise ValueError("tile-size predictions have different output shapes")
    height, width = input_shape
    delta = np.abs(tile_a.astype(np.int16) - tile_b.astype(np.int16)).astype(np.uint8)
    per_pixel = delta.astype(np.float32).mean(axis=2)
    seam = np.zeros(per_pixel.shape, dtype=bool)
    radius = scale
    for size in (tile_a_size, tile_b_size):
        for y in range(size, height, size):
            center = y * scale
            seam[max(0, center - radius) : min(seam.shape[0], center + radius), :] = True
        for x in range(size, width, size):
            center = x * scale
            seam[:, max(0, center - radius) : min(seam.shape[1], center + radius)] = True
    edge = np.zeros(per_pixel.shape, dtype=bool)
    edge_width = scale
    edge[:edge_width, :] = True
    edge[-edge_width:, :] = True
    edge[:, :edge_width] = True
    edge[:, -edge_width:] = True
    interior = ~(seam | edge)

    def mean_or_nan(mask: np.ndarray) -> float:
        return float(per_pixel[mask].mean()) if mask.any() else math.nan

    return {
        "output_height": int(tile_a.shape[0]),
        "output_width": int(tile_a.shape[1]),
        "tile_sizes_input_pixels": [tile_a_size, tile_b_size],
        "tile_boundary_band_output_pixels": radius,
        "overall_mean_absolute_difference_dn": float(per_pixel.mean()),
        "overall_max_absolute_difference_dn": int(delta.max()),
        "seam_band_mean_absolute_difference_dn": mean_or_nan(seam),
        "non_seam_interior_mean_absolute_difference_dn": mean_or_nan(interior),
        "outer_edge_mean_absolute_difference_dn": mean_or_nan(edge),
        "seam_pixels": int(seam.sum()),
        "edge_pixels": int(edge.sum()),
    }


def _save_tile_delta(
    tile_a: np.ndarray,
    tile_b: np.ndarray,
    destination: Path,
    tile_sizes: tuple[int, int],
) -> None:
    delta = np.abs(tile_a.astype(np.int16) - tile_b.astype(np.int16)).mean(axis=2)
    scale = max(float(np.percentile(delta, 99)), 1.0)
    heat = np.clip(delta * 255.0 / scale, 0, 255).astype(np.uint8)
    color = np.stack((heat, np.minimum(heat.astype(np.uint16) * 2, 255).astype(np.uint8), 255 - heat), axis=2)
    heatmap = Image.fromarray(color, "RGB")
    canvas = Image.new("RGB", (heatmap.width, heatmap.height + 42), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text(
        (12, 11),
        f"Tiled output difference: x{tile_sizes[0]} vs x{tile_sizes[1]} input tiles; p99 display scale; max {int(delta.max())} DN",
        font=font,
        fill=(24, 43, 61),
    )
    canvas.paste(heatmap, (0, 42))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="PNG", optimize=True)


def _sample_metrics(
    reference: np.ndarray,
    predictions: dict[str, np.ndarray],
    ssim_chunk_rows: int,
) -> dict[str, Any]:
    return {
        name: rgb_metrics(
            image,
            reference,
            data_range=255.0,
            ssim_chunk_rows=ssim_chunk_rows,
        )
        for name, image in predictions.items()
    }


def _write_markdown_report(
    result: dict[str, Any],
    manifest: dict[str, Any],
    metrics_json: Path,
    metrics_csv: Path,
    metrics_md: Path,
    seam_figure: Path,
) -> None:
    """Render the Markdown report from saved metrics and provenance metadata."""
    samples = result["samples"]
    provenance = {sample["sample_id"]: sample for sample in manifest["samples"]}
    device = result["device"]
    configuration = result["configuration"]
    aggregate = result["aggregate_weighted_metrics"]
    determinism = result["determinism_repeat_check"]
    seam_report = result["large_image_tile_agreement"]
    lines = [
        "# Task 006C: RGB robustness and validation",
        "",
        "> **Synthetic display-image experiment only.** No sample has a genuine sensor-matched LR/HR pair.",
        "",
        f"Model: `{result['model']}`, checkpoint SHA-256 `{result['weights_sha256']}`.",
        (
            f"Device: CUDA available={device['cuda_available']}, "
            f"GPU={device['cuda_name'] or 'unavailable'}; CPU benchmark sample="
            f"`{configuration['cpu_benchmark_sample_id']}`."
        ),
        (
            f"Tiles: size {configuration['tile_size']}, halo {configuration['tile_pad']}; "
            "warm-up excluded from inference timing."
        ),
        "",
        "## Data provenance and licenses",
        "",
        "| Sample | Source | Display dimensions (W x H) | License and attribution |",
        "|---|---|---:|---|",
    ]
    for record in samples:
        sample = provenance[record["sample_id"]]
        width, height = sample["decoded_dimensions_width_height"]
        source_link = f"[{sample['source_family']}]({sample['source_page']})"
        lines.append(
            f"| `{record['sample_id']}` | {source_link}: {sample['title']} | {width} x {height} | "
            f"{sample['license']}; {sample['attribution']} |"
        )
    lines.extend(
        [
            "",
            "## Per-image synthetic metrics",
            "",
            "| Image | Method | PSNR (dB) | SSIM | MAE (8-bit) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for record in samples:
        for method, values in record["metrics"].items():
            pooled = values["pooled"]
            lines.append(
                f"| `{record['sample_id']}` | {method} | {pooled['psnr_db']:.6f} | "
                f"{pooled['ssim']:.6f} | {pooled['mae']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Aggregate weighted synthetic metrics",
            "",
            "Pixel metrics are weighted by valid RGB channel samples; SSIM is weighted by valid channel windows.",
            "",
            "| Method | PSNR (dB) | SSIM | MAE (8-bit) |",
            "|---|---:|---:|---:|",
        ]
    )
    for method, values in aggregate.items():
        lines.append(
            f"| {method} | {values['psnr_db']:.6f} | {values['ssim']:.6f} | {values['mae']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Inference benchmark",
            "",
            "| Image | Backend | Seconds | Input MP/s | Tiles | Peak CUDA allocated / reserved (bytes) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for record in samples:
        for backend in ("cuda", "cpu"):
            if backend not in record["inference"]:
                continue
            stats = record["inference"][backend]
            lines.append(
                f"| `{record['sample_id']}` | {backend} | {stats['elapsed_seconds']:.6f} | "
                f"{stats['input_megapixels_per_second']:.4f} | {stats['tiles']} | "
                f"{stats['peak_cuda_allocated_bytes']} / {stats['peak_cuda_reserved_bytes']} |"
            )
    lines.extend(
        [
            "",
            "## Determinism, color, tiling, and artifacts",
            "",
            f"Repeated inference: `{json.dumps(determinism, sort_keys=True)}`.",
            f"Largest-image tile-size agreement: `{json.dumps(seam_report, sort_keys=True)}`.",
            (
                "All decoded samples are RGB8; predictions retained RGB channel order and exact x4 output sizes. "
                "The images are display renderings; per-panel error maps use a 99th-percentile visualization scale."
            ),
            (
                "Model output changes visible texture and edges. Without sensor-matched ground truth, these changes "
                "cannot be classified as recovered geographic detail; natural-image priors may create hallucinated structure."
            ),
            "",
            "## Assessment and recommendation",
            "",
            (
                "The synthetic scores vary by source and do not measure reflectance fidelity or real acquisition quality. "
                "RGB fine-tuning is **not justified by this evidence**. First obtain licensed sensor-matched pairs with "
                "registration and validity metadata plus an untouched geographic holdout. No training was performed."
            ),
            "",
            "## Generated outputs",
            "",
            f"Metrics JSON: `{metrics_json}`; CSV: `{metrics_csv}`.",
            f"Tile agreement image: `{seam_figure if seam_report else 'not generated: CUDA unavailable'}`.",
        ]
    )
    for record in samples:
        lines.append(f"- `{record['sample_id']}` comparison: `{record['outputs'].get('figure')}`")
    lines.extend(
        [
            "",
            "Re-run from the project root with the existing environment:",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe scripts/evaluate_task006c_rgb.py --tile-size 128 --tile-pad 34 --seam-tile-size 256",
            "```",
        ]
    )
    metrics_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("task") != "006C" or not manifest.get("samples"):
        raise ValueError(f"not a Task 006C sample manifest: {manifest_path}")
    ids = [sample.get("sample_id") for sample in manifest["samples"]]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("manifest sample IDs must be non-empty and unique")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/task006c_rgb_evaluation.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints/realesrgan/realesr-general-x4v3.pth")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/generated/task006c_rgb")
    parser.add_argument("--visualization-dir", type=Path, default=ROOT / "reports/visualizations/task006c")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--tile-pad", type=int, default=34)
    parser.add_argument("--seam-tile-size", type=int, default=256)
    parser.add_argument(
        "--render-existing",
        action="store_true",
        help="create Markdown from an existing JSON/CSV run without repeating inference",
    )
    args = parser.parse_args()
    if args.tile_size <= 0 or args.seam_tile_size <= 0:
        parser.error("tile sizes must be positive")
    if args.tile_size == args.seam_tile_size:
        parser.error("--seam-tile-size must differ from --tile-size")
    manifest = _validate_manifest(args.manifest)
    metrics_json = args.output_dir / "task006c_rgb_validation.json"
    metrics_csv = args.output_dir / "task006c_rgb_validation.csv"
    metrics_md = args.output_dir / "task006c_rgb_validation.md"
    seam_figure = args.visualization_dir / "sentinel2_sahara_tile_agreement.png"
    if args.render_existing:
        if not metrics_json.is_file() or not metrics_csv.is_file():
            raise FileNotFoundError("--render-existing requires the Task 006C JSON and CSV reports")
        if metrics_md.exists():
            raise FileExistsError(f"refusing to overwrite existing Markdown report: {metrics_md}")
        saved_result = json.loads(metrics_json.read_text(encoding="utf-8"))
        _write_markdown_report(
            saved_result,
            manifest,
            metrics_json,
            metrics_csv,
            metrics_md,
            seam_figure,
        )
        print(f"Rendered Markdown report from existing metrics: {metrics_md}")
        return
    sample_outputs: dict[str, dict[str, Path]] = {}
    for sample in manifest["samples"]:
        sample_id = sample["sample_id"]
        sample_outputs[sample_id] = {
            "lr": args.output_dir / f"{sample_id}_synthetic_lr.png",
            "bicubic": args.output_dir / f"{sample_id}_bicubic_x4.png",
            "cuda": args.output_dir / f"{sample_id}_realesrgan_cuda_x4.png",
            "cpu": args.output_dir / f"{sample_id}_realesrgan_cpu_x4.png",
            "figure": args.visualization_dir / f"{sample_id}_synthetic_comparison.png",
        }
    all_outputs = [metrics_json, metrics_csv, metrics_md, seam_figure]
    all_outputs.extend(path for paths in sample_outputs.values() for path in paths.values())
    exists = [str(path) for path in all_outputs if path.exists()]
    if exists:
        raise FileExistsError("refusing to overwrite Task 006C outputs: " + ", ".join(exists))
    if not args.weights.is_file():
        raise FileNotFoundError(f"Real-ESRGAN weights not found: {args.weights}")

    source_records: list[dict[str, Any]] = []
    for sample in manifest["samples"]:
        image_path = ROOT / sample["local_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"evaluation sample not found: {image_path}")
        actual_sha = sha256_file(image_path)
        if image_path.stat().st_size != sample["local_file_size_bytes"] or actual_sha != sample["local_sha256"]:
            raise ValueError(f"sample size or SHA-256 mismatch: {image_path}")
        decoded = read_rgb_image(image_path)
        reference, crop = _crop_x4(decoded.rgb)
        height, width = reference.shape[:2]
        lr_image = Image.fromarray(reference, "RGB").resize(
            (width // 4, height // 4), Image.Resampling.BICUBIC
        )
        low = np.asarray(lr_image, dtype=np.uint8).copy()
        bicubic = np.asarray(lr_image.resize((width, height), Image.Resampling.BICUBIC), dtype=np.uint8).copy()
        source_records.append(
            {
                "sample": sample,
                "decoded_format": decoded.image_format,
                "decoded_shape_hwc": list(decoded.rgb.shape),
                "crop_removed_pixels": crop,
                "reference": reference,
                "low": low,
                "bicubic": bicubic,
                "reference_shape_hwc": list(reference.shape),
                "synthetic_lr_shape_hwc": list(low.shape),
                "input_path": image_path,
            }
        )

    gpu_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if gpu_available else None
    gpu_model: torch.nn.Module | None = None
    gpu_load_seconds: float | None = None
    if gpu_available:
        started = time.perf_counter()
        gpu_model = load_realesrgan_rgb(args.weights)
        gpu_load_seconds = time.perf_counter() - started
    cpu_started = time.perf_counter()
    cpu_model = load_realesrgan_rgb(args.weights)
    cpu_load_seconds = time.perf_counter() - cpu_started

    # Warm-up is deliberately excluded from reported inference measurements.
    warmup = np.zeros((32, 32, 3), dtype=np.uint8)
    if gpu_model is not None:
        upscale_rgb_array(warmup, gpu_model, device="cuda", tile_size=args.tile_size, tile_pad=args.tile_pad)
    upscale_rgb_array(warmup, cpu_model, device="cpu", tile_size=args.tile_size, tile_pad=args.tile_pad)

    cpu_benchmark_id = min(
        source_records, key=lambda rec: rec["low"].shape[0] * rec["low"].shape[1]
    )["sample"]["sample_id"]
    sample_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for item in source_records:
        sample = item["sample"]
        sample_id = sample["sample_id"]
        reference = item["reference"]
        low = item["low"]
        predictions: dict[str, np.ndarray] = {"bicubic": item["bicubic"]}
        timings: dict[str, Any] = {}
        if gpu_model is not None:
            gpu_prediction, gpu_stats = upscale_rgb_array(
                low, gpu_model, device="cuda", tile_size=args.tile_size, tile_pad=args.tile_pad
            )
            predictions["realesrgan_cuda"] = gpu_prediction
            timings["cuda"] = gpu_stats.__dict__ | {
                "tiles": math.ceil(low.shape[0] / gpu_stats.tile_size)
                * math.ceil(low.shape[1] / gpu_stats.tile_size),
                "input_megapixels_per_second": float(low.shape[0] * low.shape[1] / 1_000_000 / gpu_stats.elapsed_seconds),
            }
        cpu_prediction: np.ndarray | None = None
        if sample_id == cpu_benchmark_id or gpu_model is None:
            cpu_prediction, cpu_stats = upscale_rgb_array(
                low, cpu_model, device="cpu", tile_size=args.tile_size, tile_pad=args.tile_pad
            )
            predictions["realesrgan_cpu"] = cpu_prediction
            timings["cpu"] = cpu_stats.__dict__ | {
                "tiles": math.ceil(low.shape[0] / cpu_stats.tile_size)
                * math.ceil(low.shape[1] / cpu_stats.tile_size),
                "input_megapixels_per_second": float(
                    low.shape[0] * low.shape[1] / 1_000_000 / cpu_stats.elapsed_seconds
                ),
            }

        metrics = _sample_metrics(reference, predictions, ssim_chunk_rows=32)
        outputs = sample_outputs[sample_id]
        outputs["lr"].parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(low, "RGB").save(outputs["lr"], format="PNG", optimize=True)
        Image.fromarray(item["bicubic"], "RGB").save(outputs["bicubic"], format="PNG", optimize=True)
        if cpu_prediction is not None:
            Image.fromarray(cpu_prediction, "RGB").save(outputs["cpu"], format="PNG", optimize=True)
        else:
            outputs.pop("cpu")
        if gpu_model is not None:
            Image.fromarray(predictions["realesrgan_cuda"], "RGB").save(outputs["cuda"], format="PNG", optimize=True)
            _save_comparison(
                reference,
                low,
                item["bicubic"],
                predictions["realesrgan_cuda"],
                str(sample["title"]),
                outputs["figure"],
            )
        else:
            outputs.pop("cuda")
            assert cpu_prediction is not None
            _save_comparison(reference, low, item["bicubic"], cpu_prediction, str(sample["title"]), outputs["figure"])

        cpu_gpu_delta = None
        if gpu_model is not None and cpu_prediction is not None:
            delta = np.abs(predictions["realesrgan_cuda"].astype(np.int16) - cpu_prediction.astype(np.int16))
            cpu_gpu_delta = {
                "mean_absolute_difference_dn": float(delta.mean()),
                "max_absolute_difference_dn": int(delta.max()),
                "exact_match": bool(np.array_equal(predictions["realesrgan_cuda"], cpu_prediction)),
            }
        sample_record = {
            "sample_id": sample_id,
            "source_family": sample["source_family"],
            "title": sample["title"],
            "source_file": sample["local_path"],
            "source_sha256": sample["local_sha256"],
            "source_page": sample["source_page"],
            "license": sample["license"],
            "attribution": sample["attribution"],
            "decoded_format": item["decoded_format"],
            "decoded_shape_hwc": item["decoded_shape_hwc"],
            "center_crop_removed_pixels": item["crop_removed_pixels"],
            "reference_shape_hwc": item["reference_shape_hwc"],
            "synthetic_lr_shape_hwc": item["synthetic_lr_shape_hwc"],
            "valid_pixels": int(reference.shape[0] * reference.shape[1]),
            "metrics": metrics,
            "inference": timings,
            "cpu_vs_cuda_output": cpu_gpu_delta,
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
        sample_records.append(sample_record)
        for method, method_metrics in metrics.items():
            pooled = method_metrics["pooled"]
            timing = None
            if method == "realesrgan_cuda":
                timing = timings["cuda"]["elapsed_seconds"]
            elif method == "realesrgan_cpu":
                timing = timings["cpu"]["elapsed_seconds"]
            csv_rows.append(
                {
                    "scope": "cpu_benchmark" if method == "realesrgan_cpu" else "per_image",
                    "sample_id": sample_id,
                    "source_family": sample["source_family"],
                    "method": method,
                    "psnr_db": pooled["psnr_db"],
                    "ssim": pooled["ssim"],
                    "mae_8bit": pooled["mae"],
                    "valid_pixels": method_metrics["valid_pixels"],
                    "valid_channel_samples": method_metrics["valid_channel_samples"],
                    "data_range": 255,
                    "inference_seconds": timing,
                    "device": method.replace("realesrgan_", "") if method.startswith("realesrgan_") else "cpu_reference",
                }
            )

    aggregate: dict[str, Any] = {}
    method_names = ["bicubic"]
    if gpu_model is not None:
        method_names.append("realesrgan_cuda")
    else:
        method_names.append("realesrgan_cpu")
    for method in method_names:
        aggregate[method] = _aggregate([record["metrics"][method] for record in sample_records])
        csv_rows.append(
            {
                "scope": "aggregate_weighted",
                "sample_id": "ALL",
                "source_family": "Landsat+Sentinel-2",
                "method": method,
                "psnr_db": aggregate[method]["psnr_db"],
                "ssim": aggregate[method]["ssim"],
                "mae_8bit": aggregate[method]["mae"],
                "valid_pixels": None,
                "valid_channel_samples": aggregate[method]["valid_channel_samples"],
                "data_range": 255,
                "inference_seconds": None,
                "device": "aggregate",
            }
        )

    determinism: dict[str, Any] = {}
    smallest = min(source_records, key=lambda rec: rec["low"].shape[0] * rec["low"].shape[1])
    repeat_cpu, _ = upscale_rgb_array(
        smallest["low"], cpu_model, device="cpu", tile_size=args.tile_size, tile_pad=args.tile_pad
    )
    with Image.open(sample_outputs[smallest["sample"]["sample_id"]]["cpu"]) as cpu_saved:
        cpu_saved_array = np.asarray(cpu_saved.convert("RGB"), dtype=np.uint8).copy()
    cpu_delta = np.abs(repeat_cpu.astype(np.int16) - cpu_saved_array.astype(np.int16))
    determinism["cpu"] = {
        "sample_id": smallest["sample"]["sample_id"],
        "repeat_exact_match": bool(np.array_equal(repeat_cpu, cpu_saved_array)),
        "max_absolute_difference_dn": int(cpu_delta.max()),
    }
    if gpu_model is not None:
        repeat_cuda, _ = upscale_rgb_array(
            smallest["low"], gpu_model, device="cuda", tile_size=args.tile_size, tile_pad=args.tile_pad
        )
        first_cuda = next(
            record for record in sample_records if record["sample_id"] == smallest["sample"]["sample_id"]
        )["outputs"]["cuda"]
        with Image.open(first_cuda) as first_cuda_image:
            first_cuda_array = np.asarray(first_cuda_image.convert("RGB"), dtype=np.uint8).copy()
        cuda_delta = np.abs(repeat_cuda.astype(np.int16) - first_cuda_array.astype(np.int16))
        determinism["cuda"] = {
            "sample_id": smallest["sample"]["sample_id"],
            "repeat_exact_match": bool(np.array_equal(repeat_cuda, first_cuda_array)),
            "max_absolute_difference_dn": int(cuda_delta.max()),
        }

    seam_report: dict[str, Any] | None = None
    if gpu_model is not None:
        largest = max(source_records, key=lambda rec: rec["low"].shape[0] * rec["low"].shape[1])
        base = next(record for record in sample_records if record["sample_id"] == largest["sample"]["sample_id"])
        tile_a_path = base["outputs"]["cuda"]
        tile_a = np.asarray(Image.open(tile_a_path).convert("RGB"), dtype=np.uint8).copy()
        seam_prediction, seam_stats = upscale_rgb_array(
            largest["low"],
            gpu_model,
            device="cuda",
            tile_size=args.seam_tile_size,
            tile_pad=args.tile_pad,
        )
        seam_report = _tile_agreement(
            tile_a,
            seam_prediction,
            largest["low"].shape[:2],
            args.tile_size,
            args.seam_tile_size,
        ) | {"comparison_inference": seam_stats.__dict__, "sample_id": largest["sample"]["sample_id"]}
        _save_tile_delta(tile_a, seam_prediction, seam_figure, (args.tile_size, args.seam_tile_size))

    result = {
        "task": "006C",
        "evaluation_kind": manifest["evaluation_kind"],
        "scientific_satellite_validation": False,
        "manifest": str(args.manifest),
        "model": MODEL_NAME,
        "weights_sha256": sha256_file(args.weights),
        "device": {"cuda_available": gpu_available, "cuda_name": device_name},
        "configuration": {
            "tile_size": args.tile_size,
            "tile_pad": args.tile_pad,
            "seam_comparison_tile_size": args.seam_tile_size if gpu_model is not None else None,
            "gpu_model_load_seconds": gpu_load_seconds,
            "cpu_model_load_seconds": cpu_load_seconds,
            "cpu_benchmark_sample_id": cpu_benchmark_id,
            "cpu_benchmark_scope": "smallest LR sample only; GPU and bicubic cover the full set",
            "warmup_excluded_from_timing": True,
        },
        "protocol": manifest["protocol"],
        "data_provenance": manifest["samples"],
        "samples": sample_records,
        "aggregate_weighted_metrics": aggregate,
        "determinism_repeat_check": determinism,
        "large_image_tile_agreement": seam_report,
        "interpretation": (
            "All LR inputs were synthetically generated from the same display RGB image used as the reference. "
            "The set has no sensor-matched HR observations, calibrated reflectance, CRS, nodata masks, or geographic split. "
            "Results measure this synthetic display-image procedure only and do not validate scientific satellite SR."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with metrics_csv.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "scope", "sample_id", "source_family", "method", "psnr_db", "ssim", "mae_8bit",
            "valid_pixels", "valid_channel_samples", "data_range", "inference_seconds", "device",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    _write_markdown_report(
        result,
        manifest,
        metrics_json,
        metrics_csv,
        metrics_md,
        seam_figure,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
