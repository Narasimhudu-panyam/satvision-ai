"""Train a masked, single-channel ESRGAN-inspired model from completed RRDBNet pretraining."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from satvision_ai.gan_training import (
    GANTrainingConfig,
    train_esrgan,
    verify_pretraining_marker,
)
from satvision_ai.models.discriminator import DiscriminatorConfig, NIRPatchDiscriminator
from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig, count_parameters
from satvision_ai.torch_data import ProbaVNIRPatchDataset, make_dataloader
from satvision_ai.training import resolve_device, seed_everything, training_dataset_metadata


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"cannot read JSON config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON config {path}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"JSON config root must be an object: {path}")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite completion marker: {path}")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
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


def _verify_gan_checkpoint_restoration(
    checkpoint_path: Path,
    generator_config: RRDBNetConfig,
    discriminator_config: DiscriminatorConfig,
    train_config: GANTrainingConfig,
    generator: RRDBNet,
    discriminator: NIRPatchDiscriminator,
    expected_phase: str,
    pretrained_sha256: str,
    expected_epoch: int,
) -> dict[str, bool]:
    """Reload a completed GAN checkpoint and compare both networks/optimizers."""
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("phase") != expected_phase:
        raise ValueError("GAN checkpoint phase marker is missing or unexpected")
    if saved.get("pretrained_checkpoint_sha256") != pretrained_sha256:
        raise ValueError("GAN checkpoint was not initialized from the verified Phase 1 weights")
    if int(saved.get("epoch", -1)) != expected_epoch:
        raise ValueError("GAN checkpoint epoch differs from expected completion epoch")
    restored_generator = RRDBNet(generator_config)
    restored_discriminator = NIRPatchDiscriminator(discriminator_config)
    restored_generator.load_state_dict(saved["generator_state_dict"], strict=True)
    restored_discriminator.load_state_dict(saved["discriminator_state_dict"], strict=True)
    generator_matches = all(
        torch.equal(expected.detach().cpu(), restored_generator.state_dict()[name])
        for name, expected in generator.state_dict().items()
    )
    discriminator_matches = all(
        torch.equal(expected.detach().cpu(), restored_discriminator.state_dict()[name])
        for name, expected in discriminator.state_dict().items()
    )
    generator_optimizer = torch.optim.Adam(
        restored_generator.parameters(), lr=train_config.generator_learning_rate
    )
    discriminator_optimizer = torch.optim.Adam(
        restored_discriminator.parameters(), lr=train_config.discriminator_learning_rate
    )
    generator_optimizer.load_state_dict(saved["generator_optimizer_state_dict"])
    discriminator_optimizer.load_state_dict(saved["discriminator_optimizer_state_dict"])
    if not generator_optimizer.state or not discriminator_optimizer.state:
        raise ValueError("GAN checkpoint did not restore both optimizer states")
    if not (generator_matches and discriminator_matches):
        raise ValueError("pilot checkpoint model weights differ after restoration")
    return {"generator_restored": True, "discriminator_restored": True, "optimizers_restored": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/esrgan.json"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/rrdbnet.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--pretraining-marker", type=Path, default=None)
    parser.add_argument(
        "--pilot-steps",
        type=int,
        default=None,
        help="stop after this many optimizer-update attempts and write a pilot-only checkpoint",
    )
    args = parser.parse_args()
    try:
        gan_payload = _read_object(args.config)
        base_payload = _read_object(args.base_config)
        for key in ("discriminator", "training", "outputs"):
            if not isinstance(gan_payload.get(key), dict):
                raise TypeError(f"ESRGAN config requires object section {key!r}")
        for key in ("model", "data"):
            if not isinstance(base_payload.get(key), dict):
                raise TypeError(f"RRDBNet config requires object section {key!r}")

        output = gan_payload["outputs"]
        marker_path = args.pretraining_marker or Path(output["pretrained_marker_path"])
        pretrained_path, pretrained_hash, marker = verify_pretraining_marker(marker_path)
        if marker.get("validation_used_for_optimization") is not False:
            raise ValueError("pretraining marker does not guarantee validation isolation")
        device_config = args.device or str(gan_payload["training"].get("device", "auto"))
        train_config = GANTrainingConfig(**{**gan_payload["training"], "device": device_config})
        if args.pilot_steps is not None and args.pilot_steps <= 0:
            raise ValueError("--pilot-steps must be a positive integer")
        if args.pilot_steps is not None and args.resume is not None:
            raise ValueError("--pilot-steps cannot be combined with --resume")
        seed_everything(train_config.seed, deterministic=True)
        device = resolve_device(train_config.device)

        model_config = RRDBNetConfig(**base_payload["model"])
        generator = RRDBNet(model_config).to(device)
        try:
            pretrained = torch.load(pretrained_path, map_location=device, weights_only=True)
        except OSError as exc:
            raise FileNotFoundError(f"cannot read completed generator checkpoint: {exc}") from exc
        if not isinstance(pretrained, dict) or pretrained.get("model_config") != model_config.as_dict():
            raise ValueError("completed pretraining checkpoint does not match current RRDBNet config")
        if pretrained.get("training_purpose") != "rrdbnet_masked_l1_pretraining":
            raise ValueError("pretraining checkpoint is not a full masked-L1 training checkpoint")
        if int(pretrained.get("epoch", -1)) != int(marker.get("epoch", -2)):
            raise ValueError("pretraining marker epoch differs from its checkpoint")
        saved_train_config = pretrained.get("training_config", {})
        if int(saved_train_config.get("epochs", -1)) != int(pretrained.get("epoch", -2)):
            raise ValueError("pretraining checkpoint does not contain all configured epochs")
        generator.load_state_dict(pretrained["model_state_dict"], strict=True)

        discriminator_config = DiscriminatorConfig(**gan_payload["discriminator"])
        discriminator = NIRPatchDiscriminator(discriminator_config)
        data_config = base_payload["data"]
        dataset = ProbaVNIRPatchDataset(
            data_root=Path(data_config["data_root"]),
            manifest_path=Path(data_config["manifest_path"]),
            split="train",
            patch_size_lr=int(data_config["patch_size_lr"]),
            seed=train_config.seed,
            scale=float(data_config["normalization_scale"]),
            min_valid_fraction=float(data_config["min_valid_fraction"]),
            verify_hashes=bool(data_config.get("verify_hashes", True)),
        )
        if set(marker.get("training_scene_ids", [])) != set(dataset.scene_ids):
            raise ValueError("pretraining marker train scenes differ from the current train manifest")
        loader = make_dataloader(
            dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            seed=train_config.seed,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        pretrain_data = marker.get("dataset_metadata", {})
        current_data = training_dataset_metadata(loader) or {}
        if any(
            pretrain_data.get(key) != current_data.get(key)
            for key in ("split", "scene_ids", "manifest_sha256")
        ):
            raise ValueError("pretraining marker split/manifest differs from current training data")
        checkpoint_path = args.checkpoint or Path(output["checkpoint_path"])
        log_path = args.log or Path(output["log_path"])
        if checkpoint_path.exists() and args.resume is None:
            raise FileExistsError(f"GAN checkpoint exists; choose a new path or resume: {checkpoint_path}")
        if log_path.exists() and args.resume is None:
            raise FileExistsError(f"GAN log exists; choose a new path or resume: {log_path}")
        if args.pilot_steps is None and args.resume is None:
            snapshot_stem = checkpoint_path.stem.removesuffix("_latest")
            snapshots = list(
                checkpoint_path.parent.glob(f"{snapshot_stem}_epoch_*.pt")
            )
            if snapshots:
                raise FileExistsError(
                    "GAN epoch snapshots already exist; choose a new checkpoint path or resume: "
                    + ", ".join(str(path) for path in snapshots)
                )
        complete_marker = Path(output["complete_marker_path"])
        if complete_marker.exists():
            raise FileExistsError(f"GAN completion marker already exists: {complete_marker}")

        result = train_esrgan(
            generator,
            discriminator,
            loader,
            train_config,
            checkpoint_path,
            log_path,
            pretrained_hash,
            resume_from=args.resume,
            max_optimizer_steps=args.pilot_steps,
        )
        if args.pilot_steps is not None:
            restoration = _verify_gan_checkpoint_restoration(
                checkpoint_path,
                model_config,
                discriminator_config,
                train_config,
                generator,
                discriminator,
                expected_phase="esrgan_inspired_nir_pilot",
                pretrained_sha256=pretrained_hash,
                expected_epoch=0,
            )
            result["checkpoint_restored"] = restoration["generator_restored"] and restoration[
                "discriminator_restored"
            ]
            result["optimizer_states_restored"] = restoration["optimizers_restored"]
            result["checkpoint_sha256"] = _sha256(checkpoint_path)
            result["completion_marker_created"] = False
            result["proposed_full_run_epochs"] = train_config.epochs
            result["optimizer_steps_per_epoch"] = (
                len(loader) + train_config.gradient_accumulation_steps - 1
            ) // train_config.gradient_accumulation_steps
            result["proposed_full_run_optimizer_steps"] = (
                result["proposed_full_run_epochs"] * result["optimizer_steps_per_epoch"]
            )
            result["estimated_full_run_seconds"] = (
                result["elapsed_seconds"]
                * result["proposed_full_run_optimizer_steps"]
                / max(result["optimizer_update_attempts"], 1)
            )
        if args.pilot_steps is None and result["epochs_completed"] == train_config.epochs:
            restoration = _verify_gan_checkpoint_restoration(
                checkpoint_path,
                model_config,
                discriminator_config,
                train_config,
                generator,
                discriminator,
                expected_phase="esrgan_inspired_nir",
                pretrained_sha256=pretrained_hash,
                expected_epoch=train_config.epochs,
            )
            result["checkpoint_restored"] = restoration["generator_restored"] and restoration[
                "discriminator_restored"
            ]
            result["optimizer_states_restored"] = restoration["optimizers_restored"]
            result["checkpoint_sha256"] = _sha256(checkpoint_path)
            _write_json(
                complete_marker,
                {
                    "schema_version": 1,
                    "phase": "esrgan_inspired_nir_complete",
                    "complete": True,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_sha256": _sha256(checkpoint_path),
                    "pretrained_checkpoint_sha256": pretrained_hash,
                    "epoch": result["epochs_completed"],
                    "global_step": result["optimizer_steps"],
                    "training_scene_ids": dataset.scene_ids,
                    "dataset_metadata": training_dataset_metadata(loader),
                    "validation_used_for_optimization": False,
                    "generator_config": model_config.as_dict(),
                    "discriminator_config": discriminator_config.as_dict(),
                    "training_config": asdict(train_config),
                },
            )
            result["complete_marker"] = str(complete_marker)
        result["generator_parameter_count"] = count_parameters(generator)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            result["gpu_memory"] = result.get("peak_gpu_memory") or {
                "gpu_name": torch.cuda.get_device_properties(device).name,
                "total_bytes": int(torch.cuda.get_device_properties(device).total_memory),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }
        else:
            result["gpu_memory"] = None
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, FloatingPointError) as exc:
        parser.exit(1, f"ESRGAN training failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
