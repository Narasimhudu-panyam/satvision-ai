"""Synthetic-only tests for the masked ESRGAN-inspired components."""

import json
from pathlib import Path

import pytest
import torch

from satvision_ai.gan_losses import relativistic_average_gan_losses
from satvision_ai.gan_training import _fill_invalid, _valid_pixel_medians, verify_pretraining_marker
from satvision_ai.models.discriminator import DiscriminatorConfig, NIRPatchDiscriminator


def test_discriminator_output_and_receptive_field_mask_shapes() -> None:
    model = NIRPatchDiscriminator(DiscriminatorConfig(base_features=4))
    patch = torch.rand(2, 1, 96, 96)
    mask = torch.ones_like(patch, dtype=torch.bool)

    logits = model(patch)
    valid_logits = model.valid_logit_mask(mask)

    assert logits.shape == (2, 1, 3, 3)
    assert valid_logits.shape == logits.shape
    assert valid_logits.all()
    assert torch.isfinite(logits).all()


def test_discriminator_mask_excludes_any_receptive_field_touching_invalid_pixels() -> None:
    model = NIRPatchDiscriminator(DiscriminatorConfig(base_features=2))
    mask = torch.ones((1, 1, 96, 96), dtype=torch.bool)
    mask[..., 0, 0] = False

    valid_logits = model.valid_logit_mask(mask)

    assert valid_logits.any()
    assert not valid_logits.all()


def test_discriminator_rejects_too_small_inputs() -> None:
    model = NIRPatchDiscriminator(DiscriminatorConfig(base_features=2))
    with pytest.raises(ValueError, match="at least 63x63"):
        model(torch.zeros((1, 1, 62, 80)))


def test_ragan_losses_ignore_invalid_logits_and_gradients() -> None:
    real = torch.tensor([[[[1.0, 2.0, 10000.0]]]], requires_grad=True)
    fake = torch.tensor([[[[0.0, -1.0, -10000.0]]]], requires_grad=True)
    valid = torch.tensor([[[[True, True, False]]]])

    d_loss, g_loss = relativistic_average_gan_losses(real, fake, valid, valid)
    (d_loss + g_loss).backward()

    assert torch.isfinite(d_loss)
    assert torch.isfinite(g_loss)
    assert real.grad[0, 0, 0, 2].item() == 0
    assert fake.grad[0, 0, 0, 2].item() == 0


def test_ragan_rejects_masks_without_valid_receptive_fields() -> None:
    logits = torch.zeros((1, 1, 2, 2))
    invalid = torch.zeros_like(logits, dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one fully valid"):
        relativistic_average_gan_losses(logits, logits, invalid, invalid)


def test_real_and_fake_discriminator_inputs_share_reference_derived_invalid_fill() -> None:
    valid = torch.tensor([[[[True, False]]]])
    real = torch.tensor([[[[0.2, 0.0]]]])
    fake = torch.tensor([[[[0.8, 0.9]]]])
    fill = _valid_pixel_medians(real, valid)

    real_filled = _fill_invalid(real, valid, fill)
    fake_filled = _fill_invalid(fake, valid, fill)

    assert real_filled[0, 0, 0, 1].item() == pytest.approx(0.2)
    assert fake_filled[0, 0, 0, 1].item() == pytest.approx(0.2)
    assert fake_filled[0, 0, 0, 0].item() == pytest.approx(0.8)


def test_gan_requires_completed_pretraining_marker(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="finish Phase 1"):
        verify_pretraining_marker(tmp_path / "missing.json")


def test_gan_rejects_unfinished_pretraining_marker(tmp_path: Path) -> None:
    marker = tmp_path / "pretrain.json"
    marker.write_text(json.dumps({"complete": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not certify"):
        verify_pretraining_marker(marker)


def test_gan_pretraining_marker_checks_checkpoint_hash(tmp_path: Path) -> None:
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"synthetic test checkpoint bytes")
    marker = tmp_path / "pretrain.json"
    marker.write_text(
        json.dumps(
            {
                "complete": True,
                "phase": "rrdbnet_masked_l1_pretraining_complete",
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        verify_pretraining_marker(marker)
