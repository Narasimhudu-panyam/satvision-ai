"""Render training curves only from existing JSONL training records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SERIES_LABELS = {
    "train_masked_l1_normalized": "RRDBNet masked L1 (normalized DN)",
    "training_masked_l1_normalized_mean": "RRDBNet masked L1 (normalized DN)",
    "generator_total_loss_mean": "Generator total loss",
    "generator_ragan_loss_mean": "Generator relativistic loss",
    "discriminator_ragan_loss_mean": "Discriminator relativistic loss",
}


def _read_records(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"cannot read training log {path}: {exc}") from exc
    records = []
    for line_number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL record at {path}:{line_number}") from exc
        if isinstance(record, dict) and record.get("event") == "epoch":
            records.append(record)
    if not records:
        raise ValueError(f"training log has no epoch records: {path}")
    return records


def _draw_curve(title: str, points: list[tuple[int, float]], width: int = 1000, height: int = 360) -> Image.Image:
    image = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("arial.ttf", 20)
        label_font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        title_font = label_font = ImageFont.load_default()
    draw.text((24, 16), title, font=title_font, fill=(23, 38, 58))
    left, right, top, bottom = 74, width - 28, 58, height - 48
    draw.line((left, top, left, bottom, right, bottom), fill=(80, 90, 105), width=2)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_min == x_max:
        x_max = x_min + 1
    if math.isclose(y_min, y_max):
        padding = max(abs(y_min) * 0.05, 1e-6)
        y_min -= padding
        y_max += padding
    else:
        padding = (y_max - y_min) * 0.05
        y_min -= padding
        y_max += padding
    mapped = [
        (
            round(left + (x - x_min) * (right - left) / (x_max - x_min)),
            round(bottom - (y - y_min) * (bottom - top) / (y_max - y_min)),
        )
        for x, y in points
    ]
    if len(mapped) == 1:
        x, y = mapped[0]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(22, 128, 170))
    else:
        draw.line(mapped, fill=(22, 128, 170), width=3)
        for x, y in mapped:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(22, 128, 170))
    draw.text((left, bottom + 12), f"epoch {x_min}", font=label_font, fill=(55, 65, 80))
    draw.text((right - 68, bottom + 12), f"epoch {max(xs)}", font=label_font, fill=(55, 65, 80))
    draw.text((left, top - 18), f"{y_max:.6g}", font=label_font, fill=(55, 65, 80))
    draw.text((left, bottom - 12), f"{y_min:.6g}", font=label_font, fill=(55, 65, 80))
    if len(points) == 1:
        draw.text((left + 130, top), "One observed record: pilot point, not a training curve", font=label_font, fill=(150, 78, 35))
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, action="append", required=True, help="JSONL log; repeat for multiple logs")
    parser.add_argument("--output", type=Path, default=Path("reports/visualizations/task006_training_curves.png"))
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.with_suffix(".json").exists():
            raise FileExistsError(f"curve output exists; choose another path: {args.output}")
        series: list[tuple[str, list[tuple[int, float]], str, list[int]]] = []
        for log_path in args.log:
            records = _read_records(log_path)
            keys = sorted({key for record in records for key in SERIES_LABELS if key in record})
            if not keys:
                raise ValueError(f"training log contains no recognized loss fields: {log_path}")
            for key in keys:
                points = []
                for record in records:
                    value = record.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        points.append((int(record["epoch"]), float(value)))
                if points:
                    series.append((SERIES_LABELS[key], points, str(log_path), [int(r["epoch"]) for r in records]))
        if not series:
            raise ValueError("training logs contain no finite values to plot")
        charts = [_draw_curve(title, points) for title, points, _, _ in series]
        canvas = Image.new("RGB", (1000, 40 + len(charts) * 360), (238, 241, 245))
        for index, chart in enumerate(charts):
            canvas.paste(chart, (0, 20 + index * 360))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.output, format="PNG", optimize=True)
        metadata = {
            "source_logs": [str(path) for path in args.log],
            "series": [
                {"label": title, "source_log": source, "points": points, "epochs": epochs}
                for title, points, source, epochs in series
            ],
            "contains_validation_loss": False,
            "synthetic_data": False,
        }
        args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "series_count": len(series), "record_counts": [len(points) for _, points, _, _ in series]}, indent=2))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Training curve generation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
