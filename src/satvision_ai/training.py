"""Deterministic reconstruction training and safe checkpoint utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from satvision_ai.losses import masked_l1_loss
from satvision_ai.models.rrdbnet import RRDBNet


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop settings independent of model and dataset construction."""

    epochs: int = 100
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    num_workers: int = 0
    mixed_precision: bool = True
    seed: int = 42
    device: str = "auto"
    max_grad_norm: float = 1.0
    checkpoint_every_epochs: int = 1
    keep_epoch_snapshots: bool = False

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("epochs, batch_size, and gradient_accumulation_steps must be positive")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        if self.checkpoint_every_epochs <= 0:
            raise ValueError("checkpoint_every_epochs must be positive")
        if not np.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, CPU Torch, and CUDA Torch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic


def resolve_device(device_name: str) -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` and fail clearly for unavailable CUDA."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(device_name)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid device {device_name!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available to PyTorch")
    return device


def save_checkpoint(
    path: Path,
    model: RRDBNet,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    training_config: TrainingConfig,
    overwrite: bool = False,
    train_loader: DataLoader[dict[str, Any]] | None = None,
) -> None:
    """Atomically save a weights-only-loadable checkpoint and RNG state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary checkpoint already exists: {temporary}")
    checkpoint: dict[str, Any] = {
        "schema_version": 1,
        "training_purpose": "rrdbnet_masked_l1_pretraining",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "model_config": model.config.as_dict(),
        "training_config": asdict(training_config),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "dataloader_generator_state": (
            train_loader.generator.get_state()
            if train_loader is not None and train_loader.generator is not None
            else None
        ),
        "dataset_metadata": training_dataset_metadata(train_loader),
    }
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(
    path: Path,
    model: RRDBNet,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    restore_rng: bool = True,
    train_loader: DataLoader[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Restore model/training state from a trusted local weights-only checkpoint."""
    try:
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    except OSError as exc:
        raise FileNotFoundError(f"cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError(f"unsupported or invalid checkpoint format: {path}")
    expected_config = model.config.as_dict()
    if checkpoint.get("model_config") != expected_config:
        raise ValueError("checkpoint model configuration does not match the instantiated model")
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
    except (KeyError, RuntimeError, TypeError) as exc:
        raise ValueError(f"checkpoint state is incompatible: {exc}") from exc
    if restore_rng:
        cpu_state = checkpoint.get("torch_rng_state")
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
        cuda_states = checkpoint.get("cuda_rng_states", [])
        if device.type == "cuda" and cuda_states and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
        generator_state = checkpoint.get("dataloader_generator_state")
        if (
            train_loader is not None
            and train_loader.generator is not None
            and isinstance(generator_state, torch.Tensor)
        ):
            train_loader.generator.set_state(generator_state.cpu())
    return checkpoint


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Move the tensor fields from a collated PROBA-V batch to the target."""
    return (
        batch["lr"].to(device, non_blocking=device.type == "cuda"),
        batch["hr"].to(device, non_blocking=device.type == "cuda"),
        batch["valid_mask"].to(device, non_blocking=device.type == "cuda"),
    )


@torch.no_grad()
def validate_masked_l1(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
) -> float:
    """Compute valid-pixel-weighted normalized L1 on a validation loader."""
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    valid_count = 0
    try:
        for batch in loader:
            lr, hr, valid = _move_batch(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp and device.type == "cuda",
            ):
                prediction = model(lr)
                loss = masked_l1_loss(prediction, hr, valid)
            pixels = int(valid.sum().item())
            weighted_loss += float(loss.item()) * pixels
            valid_count += pixels
    finally:
        model.train(was_training)
    if valid_count == 0:
        raise ValueError("validation loader yielded no valid pixels")
    return weighted_loss / valid_count


def train_model(
    model: RRDBNet,
    train_loader: DataLoader[dict[str, Any]],
    config: TrainingConfig,
    checkpoint_path: Path,
    log_path: Path,
    validation_loader: DataLoader[dict[str, Any]] | None = None,
    max_optimizer_steps: int | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Run masked L1 training, optional validation logging, and epoch checkpoints."""
    if max_optimizer_steps is not None and max_optimizer_steps <= 0:
        raise ValueError("max_optimizer_steps must be positive or None")
    checkpoint_path = Path(checkpoint_path)
    log_path = Path(log_path)
    resume_is_output = resume_from is not None and Path(resume_from).resolve() == checkpoint_path.resolve()
    if checkpoint_path.exists() and not resume_is_output:
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {checkpoint_path}")

    device = resolve_device(config.device)
    model.to(device)
    use_amp = config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    global_step = 0
    first_epoch = 0
    if resume_from is not None:
        saved = load_checkpoint(
            resume_from,
            model,
            device,
            optimizer=optimizer,
            scaler=scaler,
            train_loader=train_loader,
        )
        if saved.get("training_purpose") != "rrdbnet_masked_l1_pretraining":
            raise ValueError(
                "resume checkpoint is not a SatVision RRDBNet masked-L1 pretraining checkpoint; "
                "Task 005 smoke checkpoints and pilot checkpoints cannot be resumed as full training"
            )
        if saved.get("training_config") != asdict(config):
            raise ValueError("resume checkpoint training config differs from the current config")
        if saved.get("dataset_metadata") != training_dataset_metadata(train_loader):
            raise ValueError("resume checkpoint dataset/manifest metadata differs from the current dataset")
        first_epoch = int(saved.get("epoch", 0))
        global_step = int(saved.get("global_step", 0))
        if first_epoch >= config.epochs:
            raise ValueError("checkpoint epoch is already at or beyond configured total epochs")
    started = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_written = resume_is_output
    last_epoch_loss: float | None = None
    last_validation_loss: float | None = None
    last_gradient_norm: float | None = None
    last_gradient_parameter_count = 0
    last_epoch_gpu_memory: dict[str, int] | None = None
    peak_training_gpu_memory = {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    consecutive_nonfinite_gradient_updates = 0
    consecutive_nonfinite_loss_batches = 0

    with log_path.open("a", encoding="utf-8") as log_stream:
        for epoch in range(first_epoch, config.epochs):
            dataset = train_loader.dataset
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_microbatches = 0
            accumulated_valid_weight = 0.0
            weighted_epoch_loss = 0.0
            epoch_valid_pixels = 0
            pending_loss = 0.0
            epoch_scenes: set[str] = set()
            epoch_lr_frames: set[str] = set()
            skipped_gradient_updates = 0
            skipped_nonfinite_loss_batches = 0
            epoch_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            def optimizer_update(epoch_number: int = epoch + 1) -> None:
                nonlocal global_step, accumulated_microbatches, accumulated_valid_weight
                nonlocal last_gradient_norm, last_gradient_parameter_count
                nonlocal consecutive_nonfinite_gradient_updates, skipped_gradient_updates
                scaler.unscale_(optimizer)
                gradient_parameters = 0
                has_nonfinite_gradient = False
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        gradient_parameters += 1
                        if not bool(torch.isfinite(parameter.grad).all()):
                            has_nonfinite_gradient = True
                            break
                        parameter.grad.div_(accumulated_valid_weight)
                if gradient_parameters == 0:
                    raise RuntimeError("backward pass produced no parameter gradients")
                if has_nonfinite_gradient:
                    consecutive_nonfinite_gradient_updates += 1
                    skipped_gradient_updates += 1
                    scale_before = float(scaler.get_scale())
                    if use_amp:
                        # GradScaler has recorded the overflow during unscale_; step skips the
                        # update and update() backs off the scale for the next accumulation.
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_microbatches = 0
                    accumulated_valid_weight = 0.0
                    log_stream.write(
                        json.dumps(
                            {
                                "event": "nonfinite_gradient_update_skipped",
                                "epoch": epoch_number,
                                "global_step": global_step,
                                "consecutive_events": consecutive_nonfinite_gradient_updates,
                                "scale_before": scale_before,
                                "scale_after": float(scaler.get_scale()),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    log_stream.flush()
                    if consecutive_nonfinite_gradient_updates >= 3 or not use_amp:
                        log_stream.write(
                            json.dumps(
                                {
                                    "event": "persistent_numerical_instability_stop",
                                    "epoch": epoch_number,
                                    "global_step": global_step,
                                    "reason": "three consecutive non-finite gradient updates"
                                    if use_amp
                                    else "non-finite gradients without mixed precision recovery",
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        log_stream.flush()
                        raise FloatingPointError(
                            "persistent non-finite gradients; stopped at the last saved checkpoint"
                        )
                    return

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.max_grad_norm, error_if_nonfinite=False
                )
                if not bool(torch.isfinite(grad_norm)):
                    consecutive_nonfinite_gradient_updates += 1
                    skipped_gradient_updates += 1
                    scale_before = float(scaler.get_scale())
                    if use_amp:
                        scaler.update(new_scale=max(scale_before * 0.5, 1.0))
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_microbatches = 0
                    accumulated_valid_weight = 0.0
                    log_stream.write(
                        json.dumps(
                            {
                                "event": "nonfinite_gradient_norm_update_skipped",
                                "epoch": epoch_number,
                                "global_step": global_step,
                                "consecutive_events": consecutive_nonfinite_gradient_updates,
                                "scale_before": scale_before,
                                "scale_after": float(scaler.get_scale()),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    log_stream.flush()
                    if consecutive_nonfinite_gradient_updates >= 3 or not use_amp:
                        raise FloatingPointError(
                            "persistent non-finite gradient norm; stopped at the last saved checkpoint"
                        )
                    return

                last_gradient_norm = float(grad_norm.item())
                last_gradient_parameter_count = gradient_parameters
                scaler.step(optimizer)
                scaler.update()
                consecutive_nonfinite_gradient_updates = 0
                optimizer.zero_grad(set_to_none=True)
                accumulated_microbatches = 0
                accumulated_valid_weight = 0.0
                global_step += 1

            for batch in train_loader:
                lr, hr, valid = _move_batch(batch, device)
                epoch_scenes.update(str(value) for value in batch["scene_id"])
                epoch_lr_frames.update(str(value) for value in batch["lr_frame"])
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    prediction = model(lr)
                    loss = masked_l1_loss(prediction, hr, valid)
                if not bool(torch.isfinite(loss)):
                    skipped_nonfinite_loss_batches += 1
                    consecutive_nonfinite_loss_batches += 1
                    discarded_accumulation = accumulated_microbatches
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_microbatches = 0
                    accumulated_valid_weight = 0.0
                    log_stream.write(
                        json.dumps(
                            {
                                "event": "nonfinite_loss_batch_skipped",
                                "epoch": epoch + 1,
                                "global_step": global_step,
                                "consecutive_events": consecutive_nonfinite_loss_batches,
                                "discarded_accumulation_microbatches": discarded_accumulation,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    log_stream.flush()
                    if consecutive_nonfinite_loss_batches >= 3:
                        log_stream.write(
                            json.dumps(
                                {
                                    "event": "persistent_numerical_instability_stop",
                                    "epoch": epoch + 1,
                                    "global_step": global_step,
                                    "reason": "three consecutive non-finite loss batches",
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        log_stream.flush()
                        raise FloatingPointError(
                            "persistent non-finite losses; stopped at the last saved checkpoint"
                        )
                    continue
                consecutive_nonfinite_loss_batches = 0
                count = int(valid.sum().item())
                pixels_per_sample = int(valid[0].numel())
                normalization_pixels = int(train_loader.batch_size or 1) * pixels_per_sample
                valid_weight = count / normalization_pixels
                scaler.scale(loss * valid_weight).backward()
                accumulated_microbatches += 1
                accumulated_valid_weight += valid_weight
                weighted_epoch_loss += float(loss.detach().item()) * count
                epoch_valid_pixels += count
                pending_loss = float(loss.detach().item())
                if accumulated_microbatches >= config.gradient_accumulation_steps:
                    optimizer_update()
                    if max_optimizer_steps is not None and global_step >= max_optimizer_steps:
                        break

            if accumulated_microbatches:
                optimizer_update()
            if epoch_valid_pixels == 0:
                raise ValueError("training loader yielded no valid pixels")
            last_epoch_loss = weighted_epoch_loss / epoch_valid_pixels
            last_validation_loss = None
            if validation_loader is not None:
                last_validation_loss = validate_masked_l1(model, validation_loader, device, use_amp)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                last_epoch_gpu_memory = {
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                }
            else:
                last_epoch_gpu_memory = None
            if last_epoch_gpu_memory is not None:
                for key, current_peak in peak_training_gpu_memory.items():
                    peak_training_gpu_memory[key] = max(
                        current_peak, last_epoch_gpu_memory[key]
                    )
            epoch_record = {
                "event": "epoch",
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_masked_l1_normalized": last_epoch_loss,
                "validation_masked_l1_normalized": last_validation_loss,
                "train_valid_pixels": epoch_valid_pixels,
                "epoch_elapsed_seconds": time.perf_counter() - epoch_started,
                "device": str(device),
                "mixed_precision": use_amp,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "gpu_memory_peak_allocated_bytes": (
                    last_epoch_gpu_memory["peak_allocated_bytes"]
                    if last_epoch_gpu_memory is not None
                    else None
                ),
                "gpu_memory_peak_reserved_bytes": (
                    last_epoch_gpu_memory["peak_reserved_bytes"]
                    if last_epoch_gpu_memory is not None
                    else None
                ),
                "last_microbatch_loss": pending_loss,
                "scene_ids_seen": sorted(epoch_scenes),
                "lr_frames_seen": sorted(epoch_lr_frames),
                "gradient_norm_before_clipping": last_gradient_norm,
                "gradient_parameter_count": last_gradient_parameter_count,
                "skipped_gradient_updates": skipped_gradient_updates,
                "skipped_nonfinite_loss_batches": skipped_nonfinite_loss_batches,
            }
            log_stream.write(json.dumps(epoch_record, allow_nan=False) + "\n")
            log_stream.flush()
            completed_epoch = epoch + 1
            should_checkpoint = (
                completed_epoch % config.checkpoint_every_epochs == 0
                or completed_epoch == config.epochs
            )
            if should_checkpoint:
                if config.keep_epoch_snapshots:
                    snapshot_path = checkpoint_path.with_name(
                        f"{checkpoint_path.stem}_epoch_{completed_epoch:04d}{checkpoint_path.suffix}"
                    )
                    save_checkpoint(
                        snapshot_path,
                        model,
                        optimizer,
                        scaler,
                        completed_epoch,
                        global_step,
                        config,
                        train_loader=train_loader,
                    )
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    scaler,
                    completed_epoch,
                    global_step,
                    config,
                    overwrite=checkpoint_written,
                    train_loader=train_loader,
                )
                checkpoint_written = True
            if max_optimizer_steps is not None and global_step >= max_optimizer_steps:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "device": str(device),
        "mixed_precision": use_amp,
        "epochs_completed": epoch + 1,
        "optimizer_steps": global_step,
        "train_masked_l1_normalized": last_epoch_loss,
        "validation_masked_l1_normalized": last_validation_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "gradient_norm_before_clipping": last_gradient_norm,
        "gradient_parameter_count": last_gradient_parameter_count,
        "scene_ids_seen": sorted(epoch_scenes),
        "lr_frames_seen": sorted(epoch_lr_frames),
        "checkpoint_path": str(checkpoint_path),
        "log_path": str(log_path),
        "last_epoch_gpu_memory_peak": last_epoch_gpu_memory,
        "peak_gpu_memory_across_epochs": (
            peak_training_gpu_memory if device.type == "cuda" else None
        ),
    }


def training_dataset_metadata(loader: DataLoader[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Return stable split/data settings and manifest hash for checkpoint auditing."""
    if loader is None:
        return None
    dataset = loader.dataset
    manifest_path = getattr(dataset, "manifest_path", None)
    manifest_hash: str | None = None
    if manifest_path is not None:
        path = Path(manifest_path)
        if not path.is_file():
            raise FileNotFoundError(f"training manifest is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest_hash = digest.hexdigest()
    attributes = (
        "split",
        "scene_ids",
        "patch_size_lr",
        "seed",
        "scale",
        "min_valid_fraction",
    )
    if not any(hasattr(dataset, attribute) for attribute in attributes):
        return None
    return {
        "split": getattr(dataset, "split", None),
        "scene_ids": sorted(getattr(dataset, "scene_ids", [])),
        "patch_size_lr": getattr(dataset, "patch_size_lr", None),
        "seed": getattr(dataset, "seed", None),
        "scale": getattr(dataset, "scale", None),
        "min_valid_fraction": getattr(dataset, "min_valid_fraction", None),
        "manifest_sha256": manifest_hash,
    }
