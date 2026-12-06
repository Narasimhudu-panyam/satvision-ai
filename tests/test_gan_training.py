"""One-batch synthetic CPU checks for GAN optimization and checkpoint output."""

import json

import torch
from torch.utils.data import DataLoader, Dataset

from satvision_ai.gan_training import (
    GANTrainingConfig,
    _check_gradients,
    _reduce_amp_scale,
    train_esrgan,
)
from satvision_ai.models.discriminator import DiscriminatorConfig, NIRPatchDiscriminator
from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig


class _OnePatchDataset(Dataset):
    def __init__(self) -> None:
        self.scene_ids = ["synthetic-train-only"]

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        if index != 0:
            raise IndexError(index)
        lr = torch.full((1, 32, 32), 0.25)
        hr = torch.nn.functional.interpolate(lr.unsqueeze(0), scale_factor=3, mode="nearest")[0]
        return {
            "lr": lr,
            "hr": hr,
            "valid_mask": torch.ones((1, 96, 96), dtype=torch.bool),
            "scene_id": "synthetic-train-only",
            "lr_frame": "synthetic-LR.png",
        }


class _FakeGradScaler:
    def __init__(self, scale: float) -> None:
        self.scale = scale

    def get_scale(self) -> float:
        return self.scale

    def update(self, *, new_scale: float) -> None:
        self.scale = new_scale


def test_gradient_check_reports_nonfinite_amp_gradient_for_recovery() -> None:
    parameter = torch.nn.Parameter(torch.ones(1))
    parameter.grad = torch.tensor([float("inf")])

    finite, norm = _check_gradients(torch.nn.ParameterList([parameter]), "generator", 1.0)

    assert not finite
    assert norm == float("inf")


def test_amp_overflow_recovery_reduces_dynamic_scale() -> None:
    scaler = _FakeGradScaler(131072.0)

    before, after = _reduce_amp_scale(scaler)  # type: ignore[arg-type]

    assert before == 131072.0
    assert after == scaler.get_scale() == 65536.0


def test_synthetic_gan_batch_updates_and_saves_weights_only_checkpoint(tmp_path) -> None:
    torch.manual_seed(4)
    dataset = _OnePatchDataset()
    loader = DataLoader(dataset, batch_size=1, generator=torch.Generator().manual_seed(4))
    generator = RRDBNet(RRDBNetConfig(num_features=4, growth_channels=2, num_rrdb_blocks=1))
    discriminator = NIRPatchDiscriminator(DiscriminatorConfig(base_features=2))
    config = GANTrainingConfig(
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=1,
        mixed_precision=False,
        seed=4,
        device="cpu",
    )
    checkpoint = tmp_path / "synthetic-esrgan.pt"
    log = tmp_path / "synthetic-esrgan.jsonl"

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = train_esrgan(
            generator,
            discriminator,
            loader,
            config,
            checkpoint,
            log,
            pretrained_sha256="synthetic-test-hash",
        )
    finally:
        torch.set_num_threads(previous_threads)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert result["epochs_completed"] == 1
    assert result["optimizer_steps"] == 1
    assert result["training_scene_ids"] == dataset.scene_ids
    assert record["valid_discriminator_logits"] > 0
    assert record["skipped_adversarial_patches"] == 0
    assert record["lambda_reconstruction"] == 1.0
    assert record["lambda_adversarial"] == config.lambda_adversarial
    assert "gpu_memory_peak_allocated_bytes" in record
    assert (tmp_path / "synthetic-esrgan_epoch_0001.pt").exists()
    assert saved["phase"] == "esrgan_inspired_nir"
    assert saved["epoch"] == 1
