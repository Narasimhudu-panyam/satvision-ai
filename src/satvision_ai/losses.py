"""Mask-aware reconstruction objectives."""

from __future__ import annotations

import torch


def masked_l1_loss(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean absolute error over valid pixels only.

    The mask must match prediction/reference exactly. Invalid locations do not
    contribute to the loss or gradients; an all-invalid batch is an error.
    """
    if prediction.shape != reference.shape or prediction.shape != valid_mask.shape:
        raise ValueError(
            "prediction, reference, and valid_mask must have identical shapes; "
            f"got {tuple(prediction.shape)}, {tuple(reference.shape)}, {tuple(valid_mask.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError("masked_l1_loss expects [B,C,H,W] tensors")
    if reference.device != prediction.device or valid_mask.device != prediction.device:
        raise ValueError("prediction, reference, and valid_mask must be on the same device")
    valid = valid_mask.to(dtype=torch.bool)
    if not bool(valid.any()):
        raise ValueError("valid_mask contains no valid pixels")
    if not bool(torch.isfinite(prediction[valid]).all()):
        raise ValueError("prediction contains non-finite valid pixels")
    if not bool(torch.isfinite(reference[valid]).all()):
        raise ValueError("reference contains non-finite valid pixels")
    absolute_error = torch.abs(prediction[valid].float() - reference[valid].float())
    return absolute_error.mean()
