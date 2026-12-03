"""Real-image PROBA-V inventory, validity, and intensity statistics."""

from __future__ import annotations

import csv
import json
import struct
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class _Stats:
    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def update(self, values: np.ndarray) -> None:
        flat = np.asarray(values).reshape(-1)
        if flat.size == 0:
            return
        numbers = flat.astype(np.float64, copy=False)
        finite = numbers[np.isfinite(numbers)]
        if finite.size == 0:
            return
        self.count += int(finite.size)
        self.total += float(finite.sum(dtype=np.float64))
        self.total_sq += float(np.square(finite).sum(dtype=np.float64))
        self.minimum = min(self.minimum, float(finite.min()))
        self.maximum = max(self.maximum, float(finite.max()))

    def as_dict(self) -> dict[str, int | float | None]:
        if not self.count:
            return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
        mean = self.total / self.count
        variance = max(0.0, self.total_sq / self.count - mean * mean)
        return {
            "count": self.count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": mean,
            "std": variance**0.5,
        }


def _png_info(path: Path) -> tuple[tuple[int, int], int, int]:
    """Read PNG width, height, and source bit depth from IHDR without rewriting it."""
    with path.open("rb") as stream:
        header = stream.read(29)
    if len(header) < 29 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError("not a complete PNG IHDR")
    width, height, bit_depth, color_type, _compression, _filter, _interlace = struct.unpack(
        ">IIBBBBB", header[16:29]
    )
    return (height, width), bit_depth, color_type


def _read_image(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    shape, source_bit_depth, color_type = _png_info(path)
    with Image.open(path) as image:
        mode = image.mode
        image.load()
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"expected a grayscale image, found array shape {array.shape}")
    if array.shape != shape:
        raise ValueError(f"decoded shape {array.shape} does not match PNG header {shape}")
    return array, {
        "shape": [int(shape[0]), int(shape[1])],
        "pillow_mode": mode,
        "decoded_dtype": str(array.dtype),
        "png_bit_depth": source_bit_depth,
        "png_color_type": color_type,
        "file_bytes": path.stat().st_size,
    }


def _scene_inventory(
    scene_dir: Path,
    split: str,
    root: Path,
    aggregates: dict[str, dict[str, _Stats]],
    descriptors: dict[str, Counter[str]],
) -> dict[str, Any]:
    scene_id = scene_dir.name
    issues: list[str] = []
    range_warnings: list[str] = []
    files: dict[str, dict[str, Any]] = {}
    hr_path = scene_dir / "HR.png"
    sm_path = scene_dir / "SM.png"
    lr_paths = sorted(scene_dir.glob("LR*.png"))

    def inspect_file(path: Path, role: str, mask: np.ndarray | None = None) -> np.ndarray | None:
        relative = path.relative_to(root).as_posix()
        if not path.is_file():
            issues.append(f"missing: {relative}")
            return None
        try:
            array, info = _read_image(path)
        except (OSError, ValueError, SyntaxError) as exc:
            issues.append(f"corrupt: {relative}: {type(exc).__name__}: {exc}")
            return None
        values = array.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            issues.append(f"non_finite: {relative}")
        files[relative] = info
        descriptors.setdefault(role, Counter()).update(
            {"mode:" + info["pillow_mode"]: 1, "dtype:" + info["decoded_dtype"]: 1,
             "shape:" + "x".join(map(str, info["shape"])): 1,
             "png_bit_depth:" + str(info["png_bit_depth"]): 1}
        )
        aggregate = aggregates.setdefault(role, {"all": _Stats(), "clear": _Stats()})
        aggregate["all"].update(values)
        if mask is not None and mask.shape == array.shape:
            aggregate["clear"].update(values[mask == 1])
        info.update({
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean(dtype=np.float64)),
        })
        return array

    hr_array: np.ndarray | None = None
    hr_mask: np.ndarray | None = None
    if split == "train":
        if not hr_path.is_file():
            issues.append(f"missing: {hr_path.relative_to(root).as_posix()}")
        else:
            hr_array = inspect_file(hr_path, "HR")
            if hr_array is not None and hr_array.shape != (384, 384):
                issues.append(f"unexpected_shape: {hr_path.relative_to(root).as_posix()} {hr_array.shape}")
    if not sm_path.is_file():
        issues.append(f"missing: {sm_path.relative_to(root).as_posix()}")
    else:
        hr_mask = inspect_file(sm_path, "HR_mask")
        if hr_mask is not None:
            if hr_array is not None and hr_mask.shape != hr_array.shape:
                issues.append(f"mask_shape_mismatch: {sm_path.relative_to(root).as_posix()}")
            if hr_array is not None and hr_mask.shape == hr_array.shape:
                _hr_group = aggregates.setdefault("HR", {"all": _Stats(), "clear": _Stats()})
                # Replace the all-pixel-only update above with aligned clear pixels.
                # The aggregate all counter remains unchanged.
                clear_values = hr_array[hr_mask == 1]
                _hr_group["clear"].update(clear_values)
                if clear_values.size and (clear_values.min() < 0 or clear_values.max() > 16383):
                    range_warnings.append("valid HR-mask pixels exceed nominal 14-bit ceiling 16383")

    if not lr_paths:
        issues.append("missing: LR*.png")
    lr_clear_percentages: list[float] = []
    lr_shapes: Counter[str] = Counter()
    for lr_path in lr_paths:
        qm_path = lr_path.with_name("QM" + lr_path.stem.removeprefix("LR") + ".png")
        if not qm_path.is_file():
            issues.append(f"missing: {qm_path.relative_to(root).as_posix()}")
            continue
        qm_array = inspect_file(qm_path, "LR_mask")
        lr_array = inspect_file(lr_path, "LR")
        if lr_array is None:
            continue
        lr_shapes["x".join(map(str, lr_array.shape))] += 1
        if lr_array.shape != (128, 128):
            issues.append(f"unexpected_shape: {lr_path.relative_to(root).as_posix()} {lr_array.shape}")
        if qm_array is None:
            continue
        if qm_array.shape != lr_array.shape:
            issues.append(f"mask_shape_mismatch: {qm_path.relative_to(root).as_posix()}")
            continue
        clear = qm_array == 1
        coverage = 100.0 * float(clear.mean())
        lr_clear_percentages.append(coverage)
        aggregates.setdefault("LR", {"all": _Stats(), "clear": _Stats()})["clear"].update(lr_array[clear])
        aggregates["LR"]["all"].update(lr_array)
        clear_values = lr_array[clear]
        if clear_values.size and (clear_values.min() < 0 or clear_values.max() > 16383):
            range_warnings.append(
                f"valid LR-mask pixels exceed nominal 14-bit ceiling 16383: {lr_path.relative_to(root).as_posix()}"
            )
    if split == "train" and hr_mask is not None and not np.any(hr_mask == 1):
        issues.append("no_valid_hr_pixels")
    if split == "train" and not any(value > 0 for value in lr_clear_percentages):
        issues.append("no_valid_lr_pixels")
    return {
        "scene_id": scene_id,
        "split": split,
        "band": scene_dir.parent.name,
        "path": scene_dir.relative_to(root).as_posix(),
        "hr_shape": list(hr_array.shape) if hr_array is not None else None,
        "lr_observation_count": len(lr_paths),
        "lr_shapes": dict(lr_shapes),
        "hr_clear_percent": (100.0 * float((hr_mask == 1).mean())) if hr_mask is not None else None,
        "lr_clear_percent_mean": float(np.mean(lr_clear_percentages)) if lr_clear_percentages else None,
        "eligible_for_labeled_sr": split == "train" and not issues,
        "issues": issues,
        "range_warnings": range_warnings,
        "files": files,
    }


def analyze_dataset(
    data_root: Path,
    synthetic_data: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Scan train/test RED and NIR archives and return measured statistics."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")
    aggregates: dict[str, dict[str, _Stats]] = {}
    descriptors: dict[str, Counter[str]] = {}
    scenes: list[dict[str, Any]] = []
    missing_roots: list[str] = []
    inspected = 0
    for split in ("train", "test"):
        for band in ("RED", "NIR"):
            band_root = data_root / split / band
            if not band_root.is_dir():
                missing_roots.append(band_root.relative_to(data_root).as_posix())
                continue
            scene_dirs = sorted(path for path in band_root.glob("imgset*") if path.is_dir())
            for scene_dir in scene_dirs:
                scenes.append(_scene_inventory(scene_dir, split, data_root, aggregates, descriptors))
                inspected += 1
                if progress is not None and inspected % 25 == 0:
                    progress(f"Scanned {inspected} scene directories; current partition {split}/{band}.")

    grouped: dict[str, Any] = {}
    for split in ("train", "test"):
        for band in ("RED", "NIR"):
            current = [scene for scene in scenes if scene["split"] == split and scene["band"] == band]
            observations = [scene["lr_observation_count"] for scene in current]
            grouped[f"{split}/{band}"] = {
                "scene_count": len(current),
                "eligible_labeled_scene_count": sum(bool(scene["eligible_for_labeled_sr"]) for scene in current),
                "lr_observation_count": {
                    "total": int(sum(observations)),
                    "min": min(observations) if observations else None,
                    "max": max(observations) if observations else None,
                    "mean": float(np.mean(observations)) if observations else None,
                },
                "hr_dimensions": dict(Counter("x".join(map(str, scene["hr_shape"])) for scene in current if scene["hr_shape"])),
                "lr_dimensions": dict(Counter(shape for scene in current for shape, count in scene["lr_shapes"].items() for _ in range(count))),
                "hr_clear_percent": {
                    "min": min((scene["hr_clear_percent"] for scene in current if scene["hr_clear_percent"] is not None), default=None),
                    "mean": float(np.mean([scene["hr_clear_percent"] for scene in current if scene["hr_clear_percent"] is not None])) if any(scene["hr_clear_percent"] is not None for scene in current) else None,
                    "max": max((scene["hr_clear_percent"] for scene in current if scene["hr_clear_percent"] is not None), default=None),
                },
                "lr_clear_percent_per_observation": {
                    "mean_across_scenes": float(np.mean([scene["lr_clear_percent_mean"] for scene in current if scene["lr_clear_percent_mean"] is not None])) if any(scene["lr_clear_percent_mean"] is not None for scene in current) else None
                },
            }
    return {
        "schema_version": 1,
        "data_root": str(data_root),
        "source_record": "https://zenodo.org/records/6327426",
        "archive": "probav_data.zip",
        "synthetic_test_data": synthetic_data,
        "expected_archive_size_bytes": 708416603,
        "expected_archive_md5": "7101101c7c91eeb5979d472861c1b784",
        "raw_images_preserved": True,
        "visualization_scaling_applies_only_to_visual_artifacts": True,
        "mask_clear_value": 1,
        "pixel_range_note": (
            "The source dataset is described as 14-bit imagery stored in 16-bit PNGs. This scan observed "
            "mask-clear pixel values above 16383; imagery was not clipped or rescaled, and this observation "
            "is reported as a range warning rather than used to exclude a scene."
        ),
        "missing_band_roots": missing_roots,
        "summary": grouped,
        "pixel_statistics": {
            role: {kind: stats.as_dict() for kind, stats in groups.items()}
            for role, groups in aggregates.items()
        },
        "image_encodings": {role: dict(counter) for role, counter in descriptors.items()},
        "scene_count": len(scenes),
        "eligible_labeled_nir_train_scene_ids": [
            scene["scene_id"] for scene in scenes if scene["split"] == "train" and scene["band"] == "NIR" and scene["eligible_for_labeled_sr"]
        ],
        "corrupt_or_missing_scenes": [scene for scene in scenes if scene["issues"]],
        "scenes_with_nominal_14_bit_range_warnings": [scene for scene in scenes if scene["range_warnings"]],
        "scenes": scenes,
    }


def write_analysis_reports(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path, Path]:
    """Write measured JSON, per-scene CSV, and human-readable Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "probav_dataset_analysis.json"
    csv_path = output_dir / "probav_dataset_scenes.csv"
    markdown_path = output_dir / "probav_dataset_analysis.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    columns = ("split", "band", "scene_id", "lr_observation_count", "hr_shape", "hr_clear_percent", "lr_clear_percent_mean", "eligible_for_labeled_sr", "issues", "range_warnings")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for scene in report["scenes"]:
            writer.writerow({
                "split": scene["split"], "band": scene["band"], "scene_id": scene["scene_id"],
                "lr_observation_count": scene["lr_observation_count"], "hr_shape": scene["hr_shape"],
                "hr_clear_percent": scene["hr_clear_percent"],
                "lr_clear_percent_mean": scene["lr_clear_percent_mean"],
                "eligible_for_labeled_sr": scene["eligible_for_labeled_sr"],
                "issues": "; ".join(scene["issues"]),
                "range_warnings": "; ".join(scene["range_warnings"]),
            })
    lines = [
        "# PROBA-V dataset analysis",
        "",
        f"Source: [Zenodo record 6327426]({report['source_record']}).",
        "Synthetic test data only; not actual PROBA-V statistics." if report["synthetic_test_data"] else "",
        (
            "Values below come from generated test arrays and are not PROBA-V results."
            if report["synthetic_test_data"]
            else "All values below were measured from the local extracted archive. No model evaluation was run."
        ),
        "Source imagery remains in its original PNG encoding; display scaling is only for visualization artifacts.",
        "",
        f"Scanned scene directories: {report['scene_count']}",
        f"Missing band roots: {', '.join(report['missing_band_roots']) if report['missing_band_roots'] else 'none'}",
        f"Scenes with missing/corrupt/shape issues: {len(report['corrupt_or_missing_scenes'])}",
        f"Scenes with valid pixels above the nominal 14-bit ceiling: {len(report['scenes_with_nominal_14_bit_range_warnings'])}",
        report["pixel_range_note"],
        "",
        "## Partitions",
        "",
        "| Split / band | Scenes | Eligible labeled | LR observations total (mean, min–max) | HR shapes | LR shapes | HR clear coverage (min / mean / max %) | Mean LR clear coverage % |",
        "|---|---:|---:|---|---|---|---|---:|",
    ]
    for key, summary in report["summary"].items():
        lr = summary["lr_observation_count"]
        clear = summary["hr_clear_percent"]
        lines.append(
            f"| {key} | {summary['scene_count']} | {summary['eligible_labeled_scene_count']} | "
            f"{lr['total']} ({lr['mean']}, {lr['min']}–{lr['max']}) | {summary['hr_dimensions']} | "
            f"{summary['lr_dimensions']} | {clear['min']} / {clear['mean']} / {clear['max']} | "
            f"{summary['lr_clear_percent_per_observation']['mean_across_scenes']} |"
        )
    lines.extend(["", "## Pixel statistics", "", "Statistics pool decoded source samples by role; clear-only summaries use the supplied masks where available.", ""])
    for role, kinds in report["pixel_statistics"].items():
        lines.append(f"### {role}")
        lines.append("")
        lines.append("| Population | Pixels | Min | Max | Mean | Standard deviation |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for kind, stats in kinds.items():
            lines.append(f"| {kind} | {stats['count']} | {stats['min']} | {stats['max']} | {stats['mean']} | {stats['std']} |")
        lines.append("")
    lines.extend(["## Missing or corrupted files", ""])
    if report["corrupt_or_missing_scenes"]:
        for scene in report["corrupt_or_missing_scenes"]:
            lines.append(f"- `{scene['path']}`: " + "; ".join(scene["issues"]))
    else:
        lines.append("None detected during this scan.")
    lines.extend(["", "## Nominal 14-bit range warnings", ""])
    if report["scenes_with_nominal_14_bit_range_warnings"]:
        for scene in report["scenes_with_nominal_14_bit_range_warnings"]:
            lines.append(f"- `{scene['path']}`: " + "; ".join(scene["range_warnings"]))
    else:
        lines.append("None detected.")
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, markdown_path
