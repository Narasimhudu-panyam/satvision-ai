"""Masked relativistic-average GAN losses for scientific single-band imagery."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_bce(logits: torch.Tensor, target: float, valid_mask: torch.Tensor) -> torch.Tensor:
    if logits.shape != valid_mask.shape:
        raise ValueError("discriminator logits and validity mask must have identical shapes")
    valid = valid_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(valid.any()):
        raise ValueError("discriminator mask contains no fully valid receptive fields")
    selected = logits[valid].float()
    labels = torch.full_like(selected, target)
    return F.binary_cross_entropy_with_logits(selected, labels)


def relativistic_average_gan_losses(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    real_valid: torch.Tensor,
    fake_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return discriminator and generator RaGAN BCE losses over valid logits.

    The discriminator target says real logits should exceed the batch's mean
    fake logit and fake logits should fall below the mean real logit. The
    generator uses the opposite targets. Means and BCE terms include only
    receptive fields that are fully inside the scene's valid-pixel mask.
    """
    if real_logits.shape != fake_logits.shape:
        raise ValueError("real and fake discriminator logits must have identical shapes")
    if real_valid.shape != real_logits.shape or fake_valid.shape != fake_logits.shape:
        raise ValueError("real/fake validity masks must match discriminator logit shapes")
    real_mask = real_valid.to(device=real_logits.device, dtype=torch.bool)
    fake_mask = fake_valid.to(device=fake_logits.device, dtype=torch.bool)
    if not bool(real_mask.any()) or not bool(fake_mask.any()):
        raise ValueError("RaGAN requires at least one fully valid real and fake logit")

    real_mean = real_logits[real_mask].float().mean()
    fake_mean = fake_logits[fake_mask].float().mean()
    real_relative = real_logits.float() - fake_mean
    fake_relative = fake_logits.float() - real_mean
    discriminator_loss = 0.5 * (
        _masked_bce(real_relative, 1.0, real_mask)
        + _masked_bce(fake_relative, 0.0, fake_mask)
    )
    generator_loss = 0.5 * (
        _masked_bce(real_relative, 0.0, real_mask)
        + _masked_bce(fake_relative, 1.0, fake_mask)
    )
    return discriminator_loss, generator_loss
