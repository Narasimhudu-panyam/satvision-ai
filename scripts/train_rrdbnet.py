"""Train the lightweight PROBA-V NIR RRDBNet or run a one-step smoke test."""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rrdbnet.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="run exactly one update on training scenes only")
    args = parser.parse_args()
    try:
        payload = _load_config(args.config)
        model_config = RRDBNetConfig(**payload["model"])
        data_config = payload["data"]
        train_config = TrainingConfig(**payload["training"])
        if args.device is not None:
            train_config = replace(train_config, device=args.device)
        if args.smoke_test:
            train_config = replace(
                train_config,
                epochs=1,
                batch_size=1,
                gradient_accumulation_steps=1,
            )

        outputs = payload["outputs"]
        checkpoint_path = args.checkpoint or Path(outputs["checkpoint_path"])
        log_path = args.log or Path(outputs["log_path"])
        summary_path = args.summary or Path(outputs["smoke_summary_path"])
        if checkpoint_path.exists():
            raise FileExistsError(f"checkpoint already exists; choose a new path: {checkpoint_path}")
        if log_path.exists():
            raise FileExistsError(f"training log already exists; choose a new path: {log_path}")
        if args.smoke_test and summary_path.exists():
            raise FileExistsError(f"smoke summary already exists; choose a new path: {summary_path}")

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
        if not args.smoke_test:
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

        smoke_started = time.perf_counter()
        result = train_model(
            model,
            train_loader,
            train_config,
            checkpoint_path,
            log_path,
            validation_loader=validation_loader,
            max_optimizer_steps=1 if args.smoke_test else None,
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
            result["smoke_total_elapsed_seconds"] = time.perf_counter() - smoke_started
            result["training_manifest_scene_ids"] = train_dataset.scene_ids
            result["gpu_memory"] = gpu_memory
            result["input_shape"] = list(input_tensor.shape)
            result["output_shape"] = list(restored_output.shape)
            result["checkpoint_restored"] = True
            result["optimizer_state_restored"] = bool(restored_optimizer.state)
            result["checkpoint_epoch"] = checkpoint_payload["epoch"]
            result["checkpoint_global_step"] = checkpoint_payload["global_step"]
            result["checkpoint_size_bytes"] = checkpoint_path.stat().st_size
            _write_json(summary_path, result)
            result["summary_path"] = str(summary_path)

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
