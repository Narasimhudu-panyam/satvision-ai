"""Reversible scaling for unsigned PROBA-V digital numbers."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

UINT16_MAX = 65535.0


def normalize_dn(values: NDArray[np.generic], scale: float = UINT16_MAX) -> NDArray[np.float32]:
    """Scale nonnegative DN values by a fixed constant without clipping.

    The inverse transform is ``normalized * scale``. Float32 introduces only
    normal floating-point rounding; source PNG arrays are never modified.
    """
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("DN values must have a numeric dtype")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization scale must be finite and positive")
    if not np.isfinite(array).all():
        raise ValueError("DN values contain non-finite values")
    if (array < 0).any() or (array > scale).any():
        raise ValueError(f"DN values must lie in [0, {scale}] before normalization")
    return array.astype(np.float32) / np.float32(scale)


def denormalize_tensor(values: torch.Tensor, scale: float = UINT16_MAX) -> torch.Tensor:
    """Map normalized model output back to DN units without clipping."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization scale must be finite and positive")
    return values.to(dtype=torch.float32) * float(scale)
