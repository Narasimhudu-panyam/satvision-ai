"""Compare bicubic, pretrained RRDBNet and ESRGAN-inspired outputs on Task 004 scenes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from satvision_ai.comparison_visualization import create_task006_comparison
from satvision_ai.evaluation import select_lr
from satvision_ai.gan_training import verify_pretraining_marker
from satvision_ai.interpolation import bicubic_upsample
from satvision_ai.metrics import masked_metrics
from satvision_ai.model_evaluation import predict_model_scene
from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig
from satvision_ai.normalization import UINT16_MAX
from satvision_ai.probav import discover_scenes
from satvision_ai.torch_data import ProbaVNIRPatchDataset
from satvision_ai.training import resolve_device


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_complete_gan_marker(path: Path, pretrained_hash: str) -> tuple[Path, dict[str, Any]]:
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"complete ESRGAN checkpoint marker is unavailable: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid ESRGAN completion marker: {path}") from exc
    if marker.get("complete") is not True or marker.get("phase") != "esrgan_inspired_nir_complete":
        raise ValueError("ESRGAN marker does not certify a completed training run")
    if marker.get("pretrained_checkpoint_sha256") != pretrained_hash:
        raise ValueError("ESRGAN model was not initialized from the verified pretrained checkpoint")
    checkpoint = Path(marker.get("checkpoint_path", ""))
    if not checkpoint.is_file() or _sha256(checkpoint) != marker.get("checkpoint_sha256"):
        raise ValueError("ESRGAN checkpoint is missing or its SHA-256 differs from the marker")
    return checkpoint, marker


def _metric_row(name: str, scene_id: str, frame: str, prediction: np.ndarray, hr: np.ndarray,
                valid: np.ndarray, data_range: float, model_output: bool) -> dict[str, Any]:
    metrics = masked_metrics(
        prediction,
        hr,
        valid,
        data_range,
        allow_prediction_outside_range=model_output,
    )
    difference = prediction[valid].astype(np.float64) - hr[valid].astype(np.float64)
    mse = float(np.mean(difference**2))
    return {
        "record_type": "scene",
        "model": name,
        "scene_id": scene_id,
        "lr_frame": frame,
        "valid_pixels": metrics.valid_pixels,
        "total_hr_pixels": int(hr.size),
        "valid_pixel_percent": 100.0 * metrics.valid_pixels / int(hr.size),
        "valid_ssim_windows": metrics.valid_ssim_windows,
        "psnr": metrics.psnr,
        "ssim": metrics.ssim,
        "mae": metrics.mae,
        "mse": mse,
    }


def _aggregate_model_rows(rows: list[dict[str, Any]], data_range: float) -> dict[str, Any]:
    """Pool Task 004 metrics without adding unmeasured timing fields."""
    valid_pixels = sum(int(row["valid_pixels"]) for row in rows)
    total_pixels = sum(int(row["total_hr_pixels"]) for row in rows)
    valid_windows = sum(int(row["valid_ssim_windows"]) for row in rows)
    if valid_pixels <= 0 or valid_windows <= 0:
        raise ValueError("cannot pool model metrics without valid pixels and SSIM windows")
    mse = sum(float(row["mse"]) * int(row["valid_pixels"]) for row in rows) / valid_pixels
    mae = sum(float(row["mae"]) * int(row["valid_pixels"]) for row in rows) / valid_pixels
    ssim = sum(float(row["ssim"]) * int(row["valid_ssim_windows"]) for row in rows) / valid_windows
    return {
        "record_type": "aggregate_pooled",
        "model": rows[0]["model"],
        "scene_id": "ALL_EVALUATED_SCENES",
        "lr_frame": "",
        "valid_pixels": valid_pixels,
        "total_hr_pixels": total_pixels,
        "valid_pixel_percent": 100.0 * valid_pixels / total_pixels,
        "valid_ssim_windows": valid_windows,
        "psnr": math.inf if mse == 0 else 10.0 * math.log10(data_range**2 / mse),
        "ssim": ssim,
        "mae": mae,
        "mse": mse,
    }


def _json_safe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Encode infinite perfect-match PSNR as JSON null, keeping CSV/Markdown values."""
    return [
        {
            key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in row.items()
        }
        for row in rows
    ]


def _write_reports(rows: list[dict[str, Any]], report_dir: Path, protocol: dict[str, Any]) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "task006_model_comparison.csv"
    json_path = report_dir / "task006_model_comparison.json"
    markdown_path = report_dir / "task006_model_comparison.md"
    targets = (csv_path, json_path, markdown_path)
    for path in targets:
        if path.exists() or path.with_name(path.name + ".tmp").exists():
            raise FileExistsError(f"comparison report already exists; choose another directory: {path}")

    data_range = float(protocol["data_range"])
    model_names = list(dict.fromkeys(row["model"] for row in rows))
    aggregate_rows = []
    for name in model_names:
        model_rows = [row for row in rows if row["model"] == name]
        aggregate = _aggregate_model_rows(model_rows, data_range)
        aggregate_rows.append(aggregate)
    all_records = rows + aggregate_rows
    fields = list(all_records[0])
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_records)
    document = {
        "created_utc": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "scene_results": _json_safe(rows),
        "aggregate_pooled": _json_safe(aggregate_rows),
        "interpretation": "The HR reference is source imagery; it is not a model prediction or a scored method.",
    }
    json_path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    lines = [
        "# Task 006 model comparison",
        "",
        f"Scenes: {', '.join(protocol['scene_ids'])}",
        f"Metric range: [0, {data_range:g}] DN. The validation scenes were not used for optimization or tuning.",
        "",
        "| Model | Pooled PSNR (dB) | Pooled SSIM | Pooled MAE (DN) | Valid pixels |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['model']} | {row['psnr']:.6f} | {row['ssim']:.6f} | "
            f"{row['mae']:.6f} | {row['valid_pixels']} |"
        )
    lines.extend(
        [
            "",
            "## Protocol and limitations",
            "",
            "- The LR frame, projected LR quality mask, HR mask, valid pixels, and metric range match Task 004.",
            "- PSNR and MAE pool valid pixels; SSIM pools fully valid 7x7 windows.",
            "- No registration correction is applied; nominal 3x raster alignment is not proof of geospatial registration.",
            "- Model predictions are not clipped. Out-of-range finite estimates remain part of the error metrics.",
            "- Learned outputs are generated estimates. Their details are not scientifically verified ground truth.",
            "- PROBA-V has multiple LR observations. This comparison uses the same single selected observation as the Task 004 bicubic baseline.",
            "",
        ]
    )
    if "ESRGAN-inspired" not in model_names:
        lines.insert(-1, "- Adversarial training was not run; this Phase 1 report compares bicubic with pretrained RRDBNet only.")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return list(targets)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=Path("configs/rrdbnet.json"))
    parser.add_argument("--pretraining-marker", type=Path, default=Path("checkpoints/task006_rrdbnet_pretrained.complete.json"))
    parser.add_argument(
        "--gan-marker",
        type=Path,
        default=None,
        help="optional; include ESRGAN only when a completed adversarial marker is supplied",
    )
    parser.add_argument("--baseline-report", type=Path, default=Path("reports/generated/probav_nir_bicubic_validation.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/generated"))
    parser.add_argument("--visualization-dir", type=Path, default=Path("reports/visualizations/task006"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--scene-ids", nargs="+", default=["imgset0626", "imgset0708", "imgset0822"])
    parser.add_argument("--data-range", type=float, default=UINT16_MAX)
    args = parser.parse_args()
    try:
        if not math.isclose(args.data_range, UINT16_MAX):
            raise ValueError("Task 006 evaluation requires the fixed Task 004 metric range of 65535")
        if len(args.scene_ids) != 3 or len(set(args.scene_ids)) != 3:
            raise ValueError("Task 006 expects the three distinct Task 004 validation scenes")
        base = json.loads(args.base_config.read_text(encoding="utf-8"))
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        if baseline.get("split") != "validation" or baseline.get("band") != "NIR":
            raise ValueError("baseline report is not the Task 004 NIR validation report")
        baseline_by_scene = {row["scene_id"]: row for row in baseline["scene_results"]}
        if set(baseline_by_scene) != set(args.scene_ids):
            raise ValueError("requested scenes do not exactly match the Task 004 baseline report")

        pretrain_path, pretrained_hash, pretrain_marker = verify_pretraining_marker(args.pretraining_marker)
        if pretrain_marker.get("validation_used_for_optimization") is not False:
            raise ValueError("pretraining marker does not guarantee validation isolation")
        gan_path: Path | None = None
        gan_marker: dict[str, Any] | None = None
        if args.gan_marker is not None:
            gan_path, gan_marker = _load_complete_gan_marker(args.gan_marker, pretrained_hash)
        device = resolve_device(args.device)
        model_config = RRDBNetConfig(**base["model"])
        pretrained_model = RRDBNet(model_config)
        try:
            pretrain_payload = torch.load(pretrain_path, map_location=device, weights_only=True)
            gan_payload = (
                torch.load(gan_path, map_location=device, weights_only=True)
                if gan_path is not None
                else None
            )
        except OSError as exc:
            raise FileNotFoundError(f"cannot load completed model checkpoint: {exc}") from exc
        if pretrain_payload.get("model_config") != model_config.as_dict():
            raise ValueError("pretrained model config differs from the project config")
        if pretrain_payload.get("training_purpose") != "rrdbnet_masked_l1_pretraining":
            raise ValueError("pretrained checkpoint is not a full masked-L1 training checkpoint")
        if int(pretrain_payload.get("epoch", -1)) != int(pretrain_marker.get("epoch", -2)):
            raise ValueError("pretraining marker epoch differs from the loaded checkpoint")
        if gan_payload is not None:
            assert gan_marker is not None
            if gan_payload.get("phase") != "esrgan_inspired_nir":
                raise ValueError("GAN checkpoint has an unsupported model phase")
            if int(gan_payload.get("epoch", -1)) != int(gan_marker.get("epoch", -2)):
                raise ValueError("ESRGAN marker epoch differs from the loaded checkpoint")
            if gan_payload.get("pretrained_checkpoint_sha256") != pretrained_hash:
                raise ValueError("GAN checkpoint does not reference the verified pretrained model")
            if gan_payload.get("generator_config") != model_config.as_dict():
                raise ValueError("GAN generator config differs from the project config")
        pretrained_model.load_state_dict(pretrain_payload["model_state_dict"], strict=True)
        pretrained_model.to(device).eval()
        gan_model: RRDBNet | None = None
        if gan_payload is not None:
            gan_model = RRDBNet(model_config)
            gan_model.load_state_dict(gan_payload["generator_state_dict"], strict=True)
            gan_model.to(device).eval()

        data = base["data"]
        output_targets = [
            args.report_dir / "task006_model_comparison.csv",
            args.report_dir / "task006_model_comparison.json",
            args.report_dir / "task006_model_comparison.md",
        ]
        for scene_id in args.scene_ids:
            figure = args.visualization_dir / f"{scene_id}_task006_comparison.png"
            output_targets.extend((figure, figure.with_suffix(".json")))
        existing_outputs = [path for path in output_targets if path.exists()]
        if existing_outputs:
            raise FileExistsError(
                "refusing to overwrite Task 006 evaluation outputs: "
                + ", ".join(str(path) for path in existing_outputs)
            )
        manifest = json.loads(Path(data["manifest_path"]).read_text(encoding="utf-8"))
        train_ids = set(manifest.get("train_scene_ids", []))
        validation_ids = set(manifest.get("validation_scene_ids", []))
        if manifest.get("scene_level_split") is not True or manifest.get("no_scene_overlap") is not True:
            raise ValueError("current dataset manifest must declare a non-overlapping scene-level split")
        if train_ids & validation_ids or set(args.scene_ids) != validation_ids:
            raise ValueError("requested evaluation scenes must exactly match the held-out manifest validation split")
        if set(pretrain_marker.get("training_scene_ids", [])) != train_ids:
            raise ValueError("pretraining marker train scenes differ from the current manifest")
        if gan_marker is not None and set(gan_marker.get("training_scene_ids", [])) != train_ids:
            raise ValueError("adversarial marker train scenes differ from the current manifest")
        manifest_hash = _sha256(Path(data["manifest_path"]))
        marker_entries = [("pretraining", pretrain_marker)]
        if gan_marker is not None:
            marker_entries.append(("adversarial", gan_marker))
        for label, marker in marker_entries:
            saved_metadata = marker.get("dataset_metadata")
            if not isinstance(saved_metadata, dict) or saved_metadata.get("manifest_sha256") != manifest_hash:
                raise ValueError(f"{label} marker manifest hash differs from the current data split")
        validation_dataset = ProbaVNIRPatchDataset(
            data_root=Path(data["data_root"]),
            manifest_path=Path(data["manifest_path"]),
            split="validation",
            patch_size_lr=None,
            seed=int(base.get("training", {}).get("seed", 42)),
            scale=float(data["normalization_scale"]),
            min_valid_fraction=float(data["min_valid_fraction"]),
            verify_hashes=bool(data.get("verify_hashes", True)),
        )
        if set(validation_dataset.scene_ids) != validation_ids:
            raise ValueError("validation dataset loader does not match the manifest holdout")
        scenes = discover_scenes(Path(data["data_root"]), "NIR", "validation")
        scene_by_id = {scene.scene_id: scene for scene in scenes}
        missing = [scene_id for scene_id in args.scene_ids if scene_id not in scene_by_id]
        if missing:
            raise FileNotFoundError(f"Task 004 validation scenes are missing: {', '.join(missing)}")
        output_rows: list[dict[str, Any]] = []
        evaluation_started = time.perf_counter()
        for scene_id in args.scene_ids:
            scene = scene_by_id[scene_id]
            selected = select_lr(scene).name
            expected_frame = baseline_by_scene[scene_id]["lr_frame"]
            if selected != expected_frame:
                raise ValueError(
                    f"selected LR frame for {scene_id} changed from Task 004 ({expected_frame} to {selected})"
                )
            pre = predict_model_scene(
                pretrained_model, scene, args.data_range, float(data["normalization_scale"]), device
            )
            adv = (
                predict_model_scene(
                    gan_model, scene, args.data_range, float(data["normalization_scale"]), device
                )
                if gan_model is not None
                else None
            )
            if pre["lr_frame"] != expected_frame or (adv is not None and adv["lr_frame"] != expected_frame):
                raise RuntimeError(f"model evaluators selected different LR frames in {scene_id}")
            bicubic = bicubic_upsample(pre["lr"].astype(np.float32), pre["hr"].shape)
            valid = pre["valid_mask"]
            if adv is not None and not np.array_equal(valid, adv["valid_mask"]):
                raise RuntimeError("model evaluators produced different validity masks")
            scene_rows = [
                _metric_row("Bicubic", scene_id, expected_frame, bicubic, pre["hr"], valid, args.data_range, False),
                _metric_row("RRDBNet pretrained", scene_id, expected_frame, pre["prediction"], pre["hr"], valid, args.data_range, True),
            ]
            if adv is not None:
                scene_rows.append(
                    _metric_row(
                        "ESRGAN-inspired",
                        scene_id,
                        expected_frame,
                        adv["prediction"],
                        adv["hr"],
                        valid,
                        args.data_range,
                        True,
                    )
                )
            reference_row = baseline_by_scene[scene_id]
            for row in scene_rows:
                if row["valid_pixels"] != reference_row["valid_pixels"]:
                    raise ValueError(f"Task 004 valid-pixel count differs for {scene_id}")
            for key in ("psnr", "ssim", "mae"):
                if not math.isclose(scene_rows[0][key], float(reference_row[key]), rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"recomputed bicubic {key} does not match Task 004 for {scene_id}")
            output_rows.extend(scene_rows)
            figure_metrics = {
                row["model"] if row["model"] != "Bicubic" else "bicubic": {
                    key: float(row[key]) for key in ("psnr", "ssim", "mae")
                }
                for row in scene_rows
            }
            create_task006_comparison(
                scene_id,
                expected_frame,
                pre["lr"],
                bicubic,
                pre["prediction"],
                adv["prediction"] if adv is not None else None,
                pre["hr"],
                pre["lr_mask"],
                pre["projected_lr_mask"],
                pre["hr_mask"],
                valid,
                figure_metrics,
                args.visualization_dir / f"{scene_id}_task006_comparison.png",
                args.data_range,
            )

        evaluation_seconds = time.perf_counter() - evaluation_started
        protocol = {
            "scene_ids": args.scene_ids,
            "data_range": args.data_range,
            "lr_selection": "Task 004 highest clear-pixel count; lexicographically smallest filename breaks ties",
            "lr_frames": {scene_id: baseline_by_scene[scene_id]["lr_frame"] for scene_id in args.scene_ids},
            "valid_mask": "Task 004 HR SM AND nearest-neighbor projected selected LR QM; fixed across all models",
            "metrics": "Task 004 masked PSNR, valid-window 7x7 SSIM, and MAE; pooled by valid pixels/windows",
            "prediction_handling": "no clipping; finite model values outside [0,65535] remain in metric errors",
            "registration": "nominal raster-grid comparison only; no registration correction",
            "validation_used_for_optimization_or_tuning": False,
            "pretrained_checkpoint_sha256": pretrained_hash,
            "esrgan_evaluated": gan_marker is not None,
            "esrgan_checkpoint_sha256": gan_marker["checkpoint_sha256"] if gan_marker is not None else None,
            "model_evaluation_seconds": evaluation_seconds,
        }
        report_paths = _write_reports(output_rows, args.report_dir, protocol)
        print(json.dumps({"report_files": [str(path) for path in report_paths], "visualization_dir": str(args.visualization_dir), "scene_rows": output_rows, "model_evaluation_seconds": evaluation_seconds}, indent=2, allow_nan=False))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Task 006 evaluation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
