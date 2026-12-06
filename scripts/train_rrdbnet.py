"""Train the lightweight PROBA-V NIR RRDBNet or run a one-step smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig, count_parameters
from satvision_ai.torch_data import ProbaVNIRPatchDataset, make_dataloader
from satvision_ai.training import (
    TrainingConfig,
    load_checkpoint,
    resolve_device,
    seed_everything,
    train_model,
    training_dataset_metadata,
)


def _load_config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"cannot read training config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"training config is invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise TypeError("training config root must be a JSON object")
    for section in ("model", "data", "training", "outputs"):
        if not isinstance(value.get(section), dict):
            raise TypeError(f"training config requires an object section named {section!r}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite smoke summary: {path}")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rrdbnet.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="run exactly one update on training scenes only")
    parser.add_argument(
        "--pilot-steps",
        type=int,
        default=None,
        help="run a bounded training-only speed/memory pilot for this many optimizer updates",
    )
    parser.add_argument(
        "--include-validation",
        action="store_true",
        help="explicitly evaluate masked L1 on validation scenes each epoch (not used for tuning)",
    )
    args = parser.parse_args()
    try:
        if args.smoke_test and args.pilot_steps is not None:
            raise ValueError("--smoke-test and --pilot-steps are mutually exclusive")
        if args.resume is not None and (args.smoke_test or args.pilot_steps is not None):
            raise ValueError("smoke tests and bounded pilots must start from fresh weights")
        if args.pilot_steps is not None and args.pilot_steps <= 0:
            raise ValueError("--pilot-steps must be positive")
        payload = _load_config(args.config)
        model_config = RRDBNetConfig(**payload["model"])
        data_config = payload["data"]
        train_config = TrainingConfig(**payload["training"])
        configured_pretraining_epochs = train_config.epochs
        if args.device is not None:
            train_config = replace(train_config, device=args.device)
        if args.pilot_steps is not None:
            train_config = replace(train_config, epochs=1)
        elif args.smoke_test:
            train_config = replace(
                train_config,
                epochs=1,
                batch_size=1,
                gradient_accumulation_steps=1,
            )

        outputs = payload["outputs"]
        checkpoint_path = args.checkpoint or Path(outputs["checkpoint_path"])
        log_path = args.log or Path(outputs["log_path"])
        if args.pilot_steps is not None:
            checkpoint_path = args.checkpoint or Path(outputs.get("pilot_checkpoint_path", "checkpoints/task006_pretrain_pilot.pt"))
            log_path = args.log or Path(outputs.get("pilot_log_path", "reports/generated/task006_pretrain_pilot.jsonl"))
        if args.smoke_test:
            summary_path = args.summary or Path(outputs["smoke_summary_path"])
        elif args.pilot_steps is not None:
            summary_path = args.summary or Path(outputs.get("pilot_summary_path", "reports/generated/task006_pretrain_pilot.json"))
        else:
            summary_path = None
        if checkpoint_path.exists() and args.resume is None:
            raise FileExistsError(f"checkpoint already exists; choose a new path: {checkpoint_path}")
        if log_path.exists() and args.resume is None:
            raise FileExistsError(f"training log already exists; choose a new path: {log_path}")
        if summary_path is not None and summary_path.exists():
            raise FileExistsError(f"run summary already exists; choose a new path: {summary_path}")

        device = resolve_device(train_config.device)
        seed_everything(train_config.seed, deterministic=True)
        model = RRDBNet(model_config).to(device)
        parameter_count = count_parameters(model)
        train_dataset = ProbaVNIRPatchDataset(
            data_root=Path(data_config["data_root"]),
            manifest_path=Path(data_config["manifest_path"]),
            split="train",
            patch_size_lr=int(data_config["patch_size_lr"]),
            seed=train_config.seed,
            scale=float(data_config["normalization_scale"]),
            min_valid_fraction=float(data_config["min_valid_fraction"]),
            verify_hashes=bool(data_config.get("verify_hashes", True)),
        )
        train_loader = make_dataloader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            seed=train_config.seed,
            num_workers=train_config.num_workers,
            pin_memory=device.type == "cuda",
        )

        validation_loader = None
        if args.include_validation and not args.smoke_test and args.pilot_steps is None:
            validation_dataset = ProbaVNIRPatchDataset(
                data_root=Path(data_config["data_root"]),
                manifest_path=Path(data_config["manifest_path"]),
                split="validation",
                patch_size_lr=None,
                seed=train_config.seed,
                scale=float(data_config["normalization_scale"]),
                min_valid_fraction=float(data_config["min_valid_fraction"]),
                verify_hashes=bool(data_config.get("verify_hashes", True)),
            )
            validation_loader = make_dataloader(
                validation_dataset,
                batch_size=1,
                shuffle=False,
                seed=train_config.seed,
                num_workers=train_config.num_workers,
                pin_memory=device.type == "cuda",
            )

        memory_start: dict[str, int] | None = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            memory_start = {
                "allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device),
                "total_bytes": torch.cuda.get_device_properties(device).total_memory,
            }
            torch.cuda.reset_peak_memory_stats(device)

        run_started = time.perf_counter()
        result = train_model(
            model,
            train_loader,
            train_config,
            checkpoint_path,
            log_path,
            validation_loader=validation_loader,
            max_optimizer_steps=1 if args.smoke_test else args.pilot_steps,
            resume_from=args.resume,
        )
        result["parameter_count"] = parameter_count
        training_gpu_peak: dict[str, int] | None = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            training_gpu_peak = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }
            properties = torch.cuda.get_device_properties(device)
            result["gpu_memory"] = {
                "gpu_name": properties.name,
                "total_bytes": int(properties.total_memory),
                **(
                    result.get("peak_gpu_memory_across_epochs")
                    or training_gpu_peak
                ),
            }
        else:
            result["gpu_memory"] = None

        if args.smoke_test:
            declared_train_ids = set(train_dataset.scene_ids)
            seen_scene_ids = set(result["scene_ids_seen"])
            if not seen_scene_ids or not seen_scene_ids.issubset(declared_train_ids):
                raise RuntimeError("smoke test accessed a scene outside the manifest training split")
            if result["optimizer_steps"] != 1:
                raise RuntimeError(f"expected one optimizer update, got {result['optimizer_steps']}")
            if (
                result["gradient_norm_before_clipping"] is None
                or not math.isfinite(result["gradient_norm_before_clipping"])
                or result["gradient_norm_before_clipping"] <= 0
            ):
                raise RuntimeError("smoke test did not verify a finite, nonzero gradient")
            if result["train_masked_l1_normalized"] is None or not math.isfinite(
                result["train_masked_l1_normalized"]
            ):
                raise RuntimeError("smoke test did not produce a finite training loss")

            sample = train_dataset[0]
            input_tensor = sample["lr"].unsqueeze(0).to(device)
            model.eval()
            with torch.inference_mode():
                expected_output = model(input_tensor)
            if not bool(torch.isfinite(expected_output).all()):
                raise RuntimeError("smoke model output contains non-finite values")

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            restored = RRDBNet(model_config).to(device)
            restored_optimizer = torch.optim.Adam(
                restored.parameters(), lr=train_config.learning_rate
            )
            restored_scaler = torch.amp.GradScaler(
                "cuda", enabled=train_config.mixed_precision and device.type == "cuda"
            )
            checkpoint_payload = load_checkpoint(
                checkpoint_path,
                restored,
                device,
                optimizer=restored_optimizer,
                scaler=restored_scaler,
                restore_rng=False,
            )
            restored.eval()
            with torch.inference_mode():
                restored_output = restored(input_tensor)
            torch.testing.assert_close(expected_output, restored_output, rtol=1e-6, atol=1e-7)
            if not restored_optimizer.state:
                raise RuntimeError("checkpoint did not restore optimizer state")
            if tuple(restored_output.shape) != (1, 1, input_tensor.shape[-2] * 3, input_tensor.shape[-1] * 3):
                raise RuntimeError("smoke model output has an unexpected scale/shape")

            gpu_memory: dict[str, int | str] | None = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                properties = torch.cuda.get_device_properties(device)
                gpu_memory = {
                    "gpu_name": properties.name,
                    "total_bytes": int(properties.total_memory),
                    "start_allocated_bytes": memory_start["allocated_bytes"] if memory_start else 0,
                    "training_peak_allocated_bytes": (
                        training_gpu_peak["peak_allocated_bytes"] if training_gpu_peak else 0
                    ),
                    "training_peak_reserved_bytes": (
                        training_gpu_peak["peak_reserved_bytes"] if training_gpu_peak else 0
                    ),
                    "checkpoint_restore_peak_allocated_bytes": int(
                        torch.cuda.max_memory_allocated(device)
                    ),
                    "checkpoint_restore_peak_reserved_bytes": int(
                        torch.cuda.max_memory_reserved(device)
                    ),
                }

            result["smoke_test"] = True
            result["smoke_total_elapsed_seconds"] = time.perf_counter() - run_started
            result["training_manifest_scene_ids"] = train_dataset.scene_ids
            result["gpu_memory"] = gpu_memory
            result["input_shape"] = list(input_tensor.shape)
            result["output_shape"] = list(restored_output.shape)
            result["checkpoint_restored"] = True
            result["optimizer_state_restored"] = bool(restored_optimizer.state)
            result["checkpoint_epoch"] = checkpoint_payload["epoch"]
            result["checkpoint_global_step"] = checkpoint_payload["global_step"]
            result["checkpoint_size_bytes"] = checkpoint_path.stat().st_size
            assert summary_path is not None
            _write_json(summary_path, result)
            result["summary_path"] = str(summary_path)

        elif args.pilot_steps is not None:
            declared_train_ids = set(train_dataset.scene_ids)
            seen_scene_ids = set(result["scene_ids_seen"])
            if not seen_scene_ids or not seen_scene_ids.issubset(declared_train_ids):
                raise RuntimeError("pilot accessed a scene outside the manifest training split")
            if result["optimizer_steps"] < args.pilot_steps:
                raise RuntimeError(
                    f"pilot stopped after {result['optimizer_steps']} updates; requested {args.pilot_steps}"
                )
            assert summary_path is not None
            microbatches_per_epoch = len(train_loader)
            estimated_microbatches = microbatches_per_epoch * configured_pretraining_epochs
            pilot_microbatches = min(args.pilot_steps * train_config.gradient_accumulation_steps, microbatches_per_epoch)
            average_microbatch_seconds = result["elapsed_seconds"] / max(pilot_microbatches, 1)
            result["pilot"] = True
            result["pilot_optimizer_steps_requested"] = args.pilot_steps
            result["pilot_microbatches_observed"] = pilot_microbatches
            result["training_manifest_scene_ids"] = train_dataset.scene_ids
            result["training_observations_per_epoch"] = len(train_dataset)
            result["configured_pretraining_epochs"] = configured_pretraining_epochs
            result["estimated_total_microbatches"] = estimated_microbatches
            result["estimated_pretraining_seconds"] = average_microbatch_seconds * estimated_microbatches
            result["estimated_pretraining_hours"] = result["estimated_pretraining_seconds"] / 3600.0
            result["estimate_assumptions"] = (
                "linear extrapolation from this training-only pilot; excludes downtime and any change in throughput; "
                "checkpoint and epoch overhead may increase actual runtime"
            )
            result["pilot_total_elapsed_seconds"] = time.perf_counter() - run_started
            if device.type == "cuda":
                properties = torch.cuda.get_device_properties(device)
                result["gpu_memory"] = {
                    "gpu_name": properties.name,
                    "total_bytes": int(properties.total_memory),
                    "start_allocated_bytes": memory_start["allocated_bytes"] if memory_start else 0,
                    "start_reserved_bytes": memory_start["reserved_bytes"] if memory_start else 0,
                    **(training_gpu_peak or {}),
                }
            else:
                result["gpu_memory"] = None
            _write_json(summary_path, result)
            result["summary_path"] = str(summary_path)

        elif result["epochs_completed"] == train_config.epochs:
            sample = train_dataset[0]
            input_tensor = sample["lr"].unsqueeze(0).to(device)
            model.eval()
            with torch.inference_mode():
                expected_output = model(input_tensor)
            restored = RRDBNet(model_config).to(device)
            restored_optimizer = torch.optim.Adam(
                restored.parameters(), lr=train_config.learning_rate
            )
            restored_scaler = torch.amp.GradScaler(
                "cuda", enabled=train_config.mixed_precision and device.type == "cuda"
            )
            checkpoint_payload = load_checkpoint(
                checkpoint_path,
                restored,
                device,
                optimizer=restored_optimizer,
                scaler=restored_scaler,
                restore_rng=False,
            )
            restored.eval()
            with torch.inference_mode():
                restored_output = restored(input_tensor)
            if not bool(torch.isfinite(expected_output).all()) or not bool(
                torch.isfinite(restored_output).all()
            ):
                raise RuntimeError("final checkpoint restoration produced non-finite model output")
            torch.testing.assert_close(expected_output, restored_output, rtol=1e-6, atol=1e-7)
            if not restored_optimizer.state:
                raise RuntimeError("final checkpoint did not restore optimizer state")
            if int(checkpoint_payload["epoch"]) != train_config.epochs:
                raise RuntimeError("final checkpoint epoch does not match configured pretraining epochs")
            result["checkpoint_restored"] = True
            result["optimizer_state_restored"] = True
            result["checkpoint_epoch"] = int(checkpoint_payload["epoch"])
            result["checkpoint_global_step"] = int(checkpoint_payload["global_step"])
            result["restoration_input_shape"] = list(input_tensor.shape)
            result["restoration_output_shape"] = list(restored_output.shape)
            result["checkpoint_size_bytes"] = checkpoint_path.stat().st_size
            marker_path = Path(outputs.get("pretraining_complete_marker_path", "checkpoints/task006_rrdbnet_pretrained.complete.json"))
            if marker_path.exists():
                raise FileExistsError(f"pretraining completion marker already exists: {marker_path}")
            manifest = json.loads(Path(data_config["manifest_path"]).read_text(encoding="utf-8"))
            _write_json(
                marker_path,
                {
                    "schema_version": 1,
                    "phase": "rrdbnet_masked_l1_pretraining_complete",
                    "complete": True,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_sha256": _sha256(checkpoint_path),
                    "epoch": result["epochs_completed"],
                    "global_step": result["optimizer_steps"],
                    "parameter_count": parameter_count,
                    "training_scene_ids": manifest["train_scene_ids"],
                    "dataset_metadata": training_dataset_metadata(train_loader),
                    "validation_used_for_optimization": False,
                    "training_config": train_config.__dict__,
                },
            )
            result["pretraining_complete_marker"] = str(marker_path)

        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        FloatingPointError,
        AssertionError,
    ) as exc:
        parser.exit(1, f"RRDBNet run failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
