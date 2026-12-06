"""Masked ESRGAN-inspired training for single-channel PROBA-V NIR imagery."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from satvision_ai.gan_losses import relativistic_average_gan_losses
from satvision_ai.losses import masked_l1_loss
from satvision_ai.models.discriminator import NIRPatchDiscriminator
from satvision_ai.models.rrdbnet import RRDBNet
from satvision_ai.training import resolve_device, training_dataset_metadata


@dataclass(frozen=True)
class GANTrainingConfig:
    """Training settings for the small NIR relativistic GAN stage."""

    epochs: int = 50
    checkpoint_every_epochs: int = 5
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    generator_learning_rate: float = 1e-5
    discriminator_learning_rate: float = 1e-5
    lambda_reconstruction: float = 1.0
    lambda_adversarial: float = 0.001
    lambda_discriminator: float = 1.0
    mixed_precision: bool = True
    seed: int = 42
    device: str = "auto"
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        numeric = (
            self.generator_learning_rate,
            self.discriminator_learning_rate,
            self.lambda_reconstruction,
            self.lambda_adversarial,
            self.lambda_discriminator,
            self.max_grad_norm,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("GAN learning rates, adversarial weight, and gradient norm must be finite")
        if (
            self.epochs <= 0
            or self.checkpoint_every_epochs <= 0
            or self.batch_size <= 0
            or self.gradient_accumulation_steps <= 0
        ):
            raise ValueError("epochs, checkpoint interval, batch size and accumulation must be positive")
        if self.batch_size != 1:
            raise ValueError("the initial 4 GiB NIR GAN configuration requires batch_size=1")
        if not 0.0 <= self.lambda_adversarial <= 1.0:
            raise ValueError("lambda_adversarial must be in [0, 1]")
        if self.lambda_reconstruction <= 0 or self.lambda_discriminator <= 0:
            raise ValueError("reconstruction and discriminator weights must be positive")
        if self.generator_learning_rate <= 0 or self.discriminator_learning_rate <= 0:
            raise ValueError("learning rates must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


def verify_pretraining_marker(marker_path: Path) -> tuple[Path, str, dict[str, Any]]:
    """Require a complete Phase 1 marker and verify the referenced checkpoint hash."""
    try:
        marker = json.loads(Path(marker_path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(
            f"completed RRDBNet pretraining marker is unavailable at {marker_path}; "
            "finish Phase 1 before adversarial training"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid RRDBNet pretraining marker: {marker_path}") from exc
    if marker.get("complete") is not True or marker.get("phase") != "rrdbnet_masked_l1_pretraining_complete":
        raise ValueError("RRDBNet marker does not certify completed masked-L1 pretraining")
    checkpoint_path = Path(marker.get("checkpoint_path", ""))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"pretrained RRDBNet checkpoint is missing: {checkpoint_path}")
    import hashlib

    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    checkpoint_hash = digest.hexdigest()
    if checkpoint_hash != marker.get("checkpoint_sha256"):
        raise ValueError("pretrained RRDBNet checkpoint SHA-256 does not match its completion marker")
    return checkpoint_path, checkpoint_hash, marker


@contextmanager
def _frozen_parameters(module: nn.Module) -> Iterator[None]:
    """Disable discriminator parameter gradients while retaining input gradients."""
    previous = [parameter.requires_grad for parameter in module.parameters()]
    try:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, required in zip(module.parameters(), previous, strict=True):
            parameter.requires_grad_(required)


def _valid_pixel_medians(image: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Compute one detached median fill value per sample from valid reference pixels."""
    medians: list[torch.Tensor] = []
    for image_sample, mask_sample in zip(image, valid, strict=True):
        selected = image_sample[mask_sample.bool()]
        if selected.numel() == 0:
            raise ValueError("GAN training patch has no valid HR pixels")
        medians.append(selected.detach().median().reshape(1, 1, 1))
    return torch.stack(medians)


def _fill_invalid(
    image: torch.Tensor, valid: torch.Tensor, fill_values: torch.Tensor
) -> torch.Tensor:
    """Use the same reference-derived fill value for real and fake D inputs."""
    output: list[torch.Tensor] = []
    for image_sample, mask_sample, fill_value in zip(image, valid, fill_values, strict=True):
        mask = mask_sample.bool()
        output.append(torch.where(mask, image_sample, fill_value))
    return torch.stack(output)


def _check_gradients(module: nn.Module, label: str, max_norm: float) -> tuple[bool, float]:
    """Check unscaled gradients, clip finite gradients, and report overflow status."""
    count = 0
    for parameter in module.parameters():
        if parameter.grad is not None:
            count += 1
            if not bool(torch.isfinite(parameter.grad).all()):
                return False, math.inf
    if count == 0:
        raise RuntimeError(f"{label} backward pass produced no gradients")
    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm, error_if_nonfinite=False)
    norm_value = float(norm.item())
    return math.isfinite(norm_value), norm_value


def _reduce_amp_scale(scaler: torch.amp.GradScaler) -> tuple[float, float]:
    """Lower the dynamic scale after an overflow and return old/new values."""
    scale_before = float(scaler.get_scale())
    scale_after = max(scale_before / 2.0, 1.0)
    scaler.update(new_scale=scale_after)
    return scale_before, scale_after


def _atomic_checkpoint(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale temporary checkpoint exists: {temporary}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _epoch_checkpoint_path(latest_path: Path, epoch: int) -> Path:
    """Return the immutable named snapshot path associated with an epoch."""
    stem = latest_path.stem.removesuffix("_latest")
    return latest_path.with_name(f"{stem}_epoch_{epoch:04d}{latest_path.suffix}")


def _save_gan_checkpoint(
    path: Path,
    generator: RRDBNet,
    discriminator: NIRPatchDiscriminator,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: GANTrainingConfig,
    epoch: int,
    global_step: int,
    train_loader: DataLoader[dict[str, Any]],
    pretrained_sha256: str,
    overwrite: bool,
    phase: str = "esrgan_inspired_nir",
    partial_epoch: int | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "phase": phase,
        "partial_epoch": partial_epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "generator_config": generator.config.as_dict(),
        "discriminator_config": discriminator.config.as_dict(),
        "training_config": asdict(config),
        "generator_optimizer_state_dict": generator_optimizer.state_dict(),
        "discriminator_optimizer_state_dict": discriminator_optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "pretrained_checkpoint_sha256": pretrained_sha256,
        "dataset_metadata": training_dataset_metadata(train_loader),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng_algorithm": np.random.get_state()[0],
        "numpy_rng_state": torch.from_numpy(np.random.get_state()[1].astype(np.int64)),
        "numpy_rng_position": int(np.random.get_state()[2]),
        "numpy_rng_has_gauss": int(np.random.get_state()[3]),
        "numpy_rng_cached_gaussian": float(np.random.get_state()[4]),
        "python_rng_state": random.getstate(),
        "dataloader_generator_state": (
            train_loader.generator.get_state() if train_loader.generator is not None else None
        ),
    }
    _atomic_checkpoint(path, payload, overwrite)


def train_esrgan(
    generator: RRDBNet,
    discriminator: NIRPatchDiscriminator,
    train_loader: DataLoader[dict[str, Any]],
    config: GANTrainingConfig,
    checkpoint_path: Path,
    log_path: Path,
    pretrained_sha256: str,
    resume_from: Path | None = None,
    max_optimizer_steps: int | None = None,
) -> dict[str, Any]:
    """Train generator/discriminator from train-split patches only.

    Invalid HR pixels are filled with the valid HR median in both real and fake
    discriminator inputs. Only discriminator logits whose entire 63-pixel
    receptive field is valid contribute to RaGAN losses.
    """
    checkpoint_path = Path(checkpoint_path)
    log_path = Path(log_path)
    if max_optimizer_steps is not None and max_optimizer_steps <= 0:
        raise ValueError("max_optimizer_steps must be positive when provided")
    if max_optimizer_steps is not None and resume_from is not None:
        raise ValueError("a bounded GAN pilot must start fresh and cannot resume")
    resuming = resume_from is not None
    if checkpoint_path.exists() and not resuming:
        raise FileExistsError(f"refusing to overwrite existing GAN checkpoint: {checkpoint_path}")
    device = resolve_device(config.device)
    generator.to(device)
    discriminator.to(device)
    use_amp = config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=config.generator_learning_rate)
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(), lr=config.discriminator_learning_rate
    )
    first_epoch = 0
    global_step = 0
    attempted_optimizer_updates = 0
    amp_overflow_updates = 0
    consecutive_amp_overflows = 0
    completed_epochs = 0
    pilot_stop_requested = False
    if resume_from is not None:
        try:
            saved = torch.load(Path(resume_from), map_location=device, weights_only=True)
        except OSError as exc:
            raise FileNotFoundError(f"cannot read GAN checkpoint {resume_from}: {exc}") from exc
        if not isinstance(saved, dict) or saved.get("phase") != "esrgan_inspired_nir":
            raise ValueError("resume checkpoint is not an ESRGAN-inspired NIR checkpoint")
        if saved.get("generator_config") != generator.config.as_dict():
            raise ValueError("resume checkpoint generator config differs from current config")
        if saved.get("discriminator_config") != discriminator.config.as_dict():
            raise ValueError("resume checkpoint discriminator config differs from current config")
        if saved.get("training_config") != asdict(config):
            raise ValueError("resume checkpoint training config differs from current config")
        if saved.get("dataset_metadata") != training_dataset_metadata(train_loader):
            raise ValueError("resume checkpoint dataset/manifest metadata differs from current dataset")
        if saved.get("pretrained_checkpoint_sha256") != pretrained_sha256:
            raise ValueError("resume checkpoint is based on a different pretrained generator")
        try:
            generator.load_state_dict(saved["generator_state_dict"], strict=True)
            discriminator.load_state_dict(saved["discriminator_state_dict"], strict=True)
            generator_optimizer.load_state_dict(saved["generator_optimizer_state_dict"])
            discriminator_optimizer.load_state_dict(saved["discriminator_optimizer_state_dict"])
            scaler.load_state_dict(saved["scaler_state_dict"])
        except (KeyError, RuntimeError, TypeError) as exc:
            raise ValueError(f"GAN checkpoint state is incompatible: {exc}") from exc
        first_epoch = int(saved["epoch"])
        global_step = int(saved["global_step"])
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        cuda_states = saved.get("cuda_rng_states", [])
        if device.type == "cuda" and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
        generator_state = saved.get("dataloader_generator_state")
        if train_loader.generator is not None and isinstance(generator_state, torch.Tensor):
            train_loader.generator.set_state(generator_state.cpu())
        numpy_state = saved.get("numpy_rng_state")
        if isinstance(numpy_state, torch.Tensor):
            np.random.set_state(
                (
                    saved["numpy_rng_algorithm"],
                    numpy_state.cpu().numpy().astype(np.uint32),
                    int(saved["numpy_rng_position"]),
                    int(saved["numpy_rng_has_gauss"]),
                    float(saved["numpy_rng_cached_gaussian"]),
                )
            )
        python_state = saved.get("python_rng_state")
        if isinstance(python_state, tuple):
            random.setstate(python_state)
    if first_epoch >= config.epochs:
        raise ValueError("GAN checkpoint epoch is already at or beyond configured total epochs")

    elapsed_started = time.perf_counter()
    checkpoint_written = checkpoint_path.exists()
    peak_allocated_bytes = 0
    peak_reserved_bytes = 0
    gpu_properties: dict[str, Any] | None = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu_properties = {"gpu_name": properties.name, "total_bytes": int(properties.total_memory)}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    epoch = first_epoch
    with log_path.open("a", encoding="utf-8") as log_stream:
        for epoch_index in range(first_epoch, config.epochs):
            epoch = epoch_index + 1
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            dataset = train_loader.dataset
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch_index)
            generator.train()
            discriminator.train()
            generator_optimizer.zero_grad(set_to_none=True)
            discriminator_optimizer.zero_grad(set_to_none=True)
            g_accumulated = d_accumulated = 0
            g_weight_sum = d_weight_sum = 0.0
            g_recon_sum = g_adv_sum = g_total_sum = d_loss_sum = 0.0
            valid_pixel_sum = 0
            d_valid_logit_sum = d_updates = skipped_adversarial = 0
            g_adv_count = d_loss_count = 0
            epoch_scene_ids: set[str] = set()
            epoch_started = time.perf_counter()
            last_g_norm = last_d_norm = 0.0
            batches_seen = 0
            attempted_at_epoch_start = attempted_optimizer_updates
            overflows_at_epoch_start = amp_overflow_updates

            def optimizer_update(epoch_number: int = epoch) -> None:
                nonlocal global_step, g_accumulated, d_accumulated, g_weight_sum, d_weight_sum
                nonlocal last_g_norm, last_d_norm, d_updates
                nonlocal attempted_optimizer_updates, amp_overflow_updates
                nonlocal consecutive_amp_overflows, pilot_stop_requested
                attempted_optimizer_updates += 1
                scaler.unscale_(generator_optimizer)
                if g_weight_sum <= 0:
                    raise RuntimeError("generator accumulation contains no valid reconstruction pixels")
                for parameter in generator.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(g_weight_sum)
                generator_finite, last_g_norm = _check_gradients(
                    generator, "generator", config.max_grad_norm
                )
                nonfinite_models = [] if generator_finite else ["generator"]
                if d_accumulated:
                    scaler.unscale_(discriminator_optimizer)
                    if d_weight_sum <= 0:
                        raise RuntimeError("discriminator accumulation has no valid logits")
                    for parameter in discriminator.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(d_weight_sum)
                    discriminator_finite, last_d_norm = _check_gradients(
                        discriminator, "discriminator", config.max_grad_norm
                    )
                    if not discriminator_finite:
                        nonfinite_models.append("discriminator")

                if nonfinite_models:
                    if not use_amp:
                        raise FloatingPointError(
                            "non-finite GAN gradients without AMP recovery: "
                            + ", ".join(nonfinite_models)
                        )
                    scale_before, scale_after = _reduce_amp_scale(scaler)
                    amp_overflow_updates += 1
                    consecutive_amp_overflows += 1
                    log_stream.write(
                        json.dumps(
                            {
                                "event": "amp_overflow_skipped_update",
                                "epoch": epoch_number,
                                "global_step": global_step,
                                "optimizer_update_attempt": attempted_optimizer_updates,
                                "nonfinite_models": nonfinite_models,
                                "consecutive_overflow_updates": consecutive_amp_overflows,
                                "scale_before": scale_before,
                                "scale_after": scale_after,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    log_stream.flush()
                    generator_optimizer.zero_grad(set_to_none=True)
                    discriminator_optimizer.zero_grad(set_to_none=True)
                    g_accumulated = d_accumulated = 0
                    g_weight_sum = d_weight_sum = 0.0
                    if consecutive_amp_overflows >= 3:
                        raise FloatingPointError(
                            "stopping after three consecutive AMP overflow updates; "
                            "latest completed-epoch checkpoint remains available"
                        )
                else:
                    scaler.step(generator_optimizer)
                    if d_accumulated:
                        scaler.step(discriminator_optimizer)
                        d_updates += 1
                    scaler.update()
                    generator_optimizer.zero_grad(set_to_none=True)
                    discriminator_optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    consecutive_amp_overflows = 0
                    g_accumulated = d_accumulated = 0
                    g_weight_sum = d_weight_sum = 0.0

                if max_optimizer_steps is not None and attempted_optimizer_updates >= max_optimizer_steps:
                    pilot_stop_requested = True

            for batch in train_loader:
                lr = batch["lr"].to(device, non_blocking=device.type == "cuda")
                hr = batch["hr"].to(device, non_blocking=device.type == "cuda")
                valid = batch["valid_mask"].to(device, non_blocking=device.type == "cuda").bool()
                if lr.shape[0] != 1:
                    raise ValueError("the current 4 GiB NIR GAN configuration requires batch_size=1")
                valid_count = int(valid.sum().item())
                if valid_count == 0:
                    raise ValueError("GAN training patch contains no valid pixels")
                batches_seen += 1
                sample_weight = valid_count / valid.numel()
                valid_pixel_sum += valid_count
                epoch_scene_ids.update(str(value) for value in batch["scene_id"])

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    fake = generator(lr)
                    reconstruction = masked_l1_loss(fake, hr, valid)
                if not bool(torch.isfinite(fake).all()) or not bool(torch.isfinite(reconstruction)):
                    raise FloatingPointError("non-finite GAN generator output or reconstruction loss")

                fill_values = _valid_pixel_medians(hr, valid)
                real_for_d = _fill_invalid(hr, valid, fill_values)
                fake_for_d = _fill_invalid(fake.detach(), valid, fill_values)
                d_valid = discriminator.valid_logit_mask(valid)
                has_valid_d = bool(d_valid.any())
                adversarial = reconstruction.new_zeros(())
                if has_valid_d:
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        real_logits = discriminator(real_for_d)
                        fake_logits = discriminator(fake_for_d)
                    d_valid_logits = int(d_valid.sum().item())
                    d_weight = d_valid_logits / d_valid.numel()
                    d_loss, _ = relativistic_average_gan_losses(
                        real_logits, fake_logits, d_valid, d_valid
                    )
                    if not bool(torch.isfinite(d_loss)):
                        raise FloatingPointError("non-finite relativistic discriminator loss")
                    scaler.scale(config.lambda_discriminator * d_loss * d_weight).backward()
                    d_accumulated += 1
                    d_weight_sum += d_weight
                    d_loss_sum += float(d_loss.detach().item())
                    d_loss_count += 1
                    d_valid_logit_sum += d_valid_logits

                    with _frozen_parameters(discriminator):
                        with torch.autocast(
                            device_type=device.type, dtype=torch.float16, enabled=use_amp
                        ):
                            real_logits_g = discriminator(real_for_d)
                            fake_logits_g = discriminator(_fill_invalid(fake, valid, fill_values))
                        _, adversarial = relativistic_average_gan_losses(
                            real_logits_g.detach(), fake_logits_g, d_valid, d_valid
                        )
                    if not bool(torch.isfinite(adversarial)):
                        raise FloatingPointError("non-finite relativistic generator loss")
                    g_adv_sum += float(adversarial.detach().item())
                    g_adv_count += 1
                else:
                    skipped_adversarial += 1

                total_generator_loss = (
                    config.lambda_reconstruction * reconstruction
                    + config.lambda_adversarial * adversarial
                )
                scaler.scale(total_generator_loss * sample_weight).backward()
                g_recon_sum += float(reconstruction.detach().item())
                g_total_sum += float(total_generator_loss.detach().item())
                g_accumulated += 1
                g_weight_sum += sample_weight
                if g_accumulated >= config.gradient_accumulation_steps:
                    optimizer_update()
                    if pilot_stop_requested:
                        break

            if g_accumulated and not pilot_stop_requested:
                optimizer_update()
            if pilot_stop_requested:
                if d_updates == 0:
                    raise ValueError(
                        "bounded GAN pilot observed no valid discriminator update; "
                        "inspect the training-scene masks before prolonged training"
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    epoch_peak_allocated = int(torch.cuda.max_memory_allocated(device))
                    epoch_peak_reserved = int(torch.cuda.max_memory_reserved(device))
                    peak_allocated_bytes = max(peak_allocated_bytes, epoch_peak_allocated)
                    peak_reserved_bytes = max(peak_reserved_bytes, epoch_peak_reserved)
                else:
                    epoch_peak_allocated = epoch_peak_reserved = None
                pilot_elapsed = time.perf_counter() - epoch_started
                pilot_record = {
                    "event": "pilot",
                    "phase": "esrgan_inspired_nir",
                    "epoch_in_progress": epoch,
                    "completed_epochs": epoch - 1,
                    "optimizer_update_attempts": attempted_optimizer_updates,
                    "optimizer_steps": global_step,
                    "training_masked_l1_normalized_mean": g_recon_sum / max(batches_seen, 1),
                    "generator_total_loss_mean": g_total_sum / max(batches_seen, 1),
                    "generator_ragan_loss_mean": g_adv_sum / max(g_adv_count, 1),
                    "discriminator_ragan_loss_mean": d_loss_sum / max(d_loss_count, 1),
                    "lambda_reconstruction": config.lambda_reconstruction,
                    "lambda_adversarial": config.lambda_adversarial,
                    "lambda_discriminator": config.lambda_discriminator,
                    "batches_seen": batches_seen,
                    "train_valid_pixels": valid_pixel_sum,
                    "valid_discriminator_logits": d_valid_logit_sum,
                    "skipped_adversarial_patches": skipped_adversarial,
                    "amp_overflow_updates": amp_overflow_updates - overflows_at_epoch_start,
                    "generator_gradient_norm_before_clipping": last_g_norm,
                    "discriminator_gradient_norm_before_clipping": last_d_norm,
                    "elapsed_seconds": pilot_elapsed,
                    "device": str(device),
                    "mixed_precision": use_amp,
                    "gpu_memory_peak_allocated_bytes": epoch_peak_allocated,
                    "gpu_memory_peak_reserved_bytes": epoch_peak_reserved,
                    "scene_ids_seen": sorted(epoch_scene_ids),
                }
                log_stream.write(json.dumps(pilot_record, allow_nan=False) + "\n")
                log_stream.flush()
                _save_gan_checkpoint(
                    checkpoint_path,
                    generator,
                    discriminator,
                    generator_optimizer,
                    discriminator_optimizer,
                    scaler,
                    config,
                    epoch - 1,
                    global_step,
                    train_loader,
                    pretrained_sha256,
                    overwrite=checkpoint_written,
                    phase="esrgan_inspired_nir_pilot",
                    partial_epoch=epoch,
                )
                checkpoint_written = True
                completed_epochs = epoch - 1
                break
            if d_updates == 0:
                raise ValueError(
                    "no discriminator update had a fully valid 63x63 receptive field; "
                    "increase training patch size or inspect training-scene masks"
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                epoch_peak_allocated = int(torch.cuda.max_memory_allocated(device))
                epoch_peak_reserved = int(torch.cuda.max_memory_reserved(device))
                peak_allocated_bytes = max(peak_allocated_bytes, epoch_peak_allocated)
                peak_reserved_bytes = max(peak_reserved_bytes, epoch_peak_reserved)
            else:
                epoch_peak_allocated = epoch_peak_reserved = None
            epoch_record = {
                "event": "epoch",
                "phase": "esrgan_inspired_nir",
                "epoch": epoch,
                "global_step": global_step,
                "training_masked_l1_normalized_mean": g_recon_sum / max(batches_seen, 1),
                "generator_total_loss_mean": g_total_sum / max(batches_seen, 1),
                "generator_ragan_loss_mean": g_adv_sum / max(g_adv_count, 1),
                "discriminator_ragan_loss_mean": d_loss_sum / max(d_loss_count, 1),
                "lambda_reconstruction": config.lambda_reconstruction,
                "lambda_adversarial": config.lambda_adversarial,
                "lambda_discriminator": config.lambda_discriminator,
                "train_valid_pixels": valid_pixel_sum,
                "valid_discriminator_logits": d_valid_logit_sum,
                "skipped_adversarial_patches": skipped_adversarial,
                "optimizer_updates_attempted": attempted_optimizer_updates - attempted_at_epoch_start,
                "amp_overflow_updates": amp_overflow_updates - overflows_at_epoch_start,
                "generator_gradient_norm_before_clipping": last_g_norm,
                "discriminator_gradient_norm_before_clipping": last_d_norm,
                "epoch_elapsed_seconds": time.perf_counter() - epoch_started,
                "device": str(device),
                "mixed_precision": use_amp,
                "gpu_memory_peak_allocated_bytes": epoch_peak_allocated,
                "gpu_memory_peak_reserved_bytes": epoch_peak_reserved,
                "scene_ids_seen": sorted(epoch_scene_ids),
            }
            log_stream.write(json.dumps(epoch_record, allow_nan=False) + "\n")
            log_stream.flush()
            completed_epochs = epoch
            should_checkpoint = (
                epoch % config.checkpoint_every_epochs == 0 or epoch == config.epochs
            )
            if should_checkpoint:
                snapshot_path = _epoch_checkpoint_path(checkpoint_path, epoch)
                _save_gan_checkpoint(
                    snapshot_path,
                    generator,
                    discriminator,
                    generator_optimizer,
                    discriminator_optimizer,
                    scaler,
                    config,
                    epoch,
                    global_step,
                    train_loader,
                    pretrained_sha256,
                    overwrite=False,
                )
                _save_gan_checkpoint(
                    checkpoint_path,
                    generator,
                    discriminator,
                    generator_optimizer,
                    discriminator_optimizer,
                    scaler,
                    config,
                    epoch,
                    global_step,
                    train_loader,
                    pretrained_sha256,
                    overwrite=checkpoint_written,
                )
                checkpoint_written = True

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "phase": "esrgan_inspired_nir",
        "device": str(device),
        "mixed_precision": use_amp,
        "epochs_completed": completed_epochs,
        "optimizer_steps": global_step,
        "optimizer_update_attempts": attempted_optimizer_updates,
        "amp_overflow_updates": amp_overflow_updates,
        "pilot": max_optimizer_steps is not None,
        "training_scene_ids": sorted(train_loader.dataset.scene_ids),
        "generator_parameter_count": sum(p.numel() for p in generator.parameters()),
        "discriminator_parameter_count": sum(p.numel() for p in discriminator.parameters()),
        "elapsed_seconds": time.perf_counter() - elapsed_started,
        "checkpoint_path": str(checkpoint_path),
        "log_path": str(log_path),
        "pretrained_checkpoint_sha256": pretrained_sha256,
        "peak_gpu_memory": (
            {
                **(gpu_properties or {}),
                "peak_allocated_bytes": peak_allocated_bytes,
                "peak_reserved_bytes": peak_reserved_bytes,
            }
            if device.type == "cuda"
            else None
        ),
    }
