"""Synthetic-array checks for interpolation; these are not satellite results."""

import numpy as np
import pytest

from satvision_ai.interpolation import bicubic_upsample, nearest_upsample_mask


def test_bicubic_upsample_preserves_shape_contract_and_constant_image() -> None:
    image = np.full((4, 5), 17, dtype=np.uint16)
    output = bicubic_upsample(image, (12, 15), data_range=100)
    assert output.shape == (12, 15)
    assert output.dtype == np.float32
    np.testing.assert_allclose(output, 17, atol=1e-5)


def test_bicubic_clips_overshoot_to_explicit_data_range() -> None:
    image = np.array([[0, 100], [100, 0]], dtype=np.float32)
    output = bicubic_upsample(image, (6, 6), data_range=80)
    assert output.min() >= 0
    assert output.max() <= 80


@pytest.mark.parametrize("image,shape", [(np.ones((2, 2, 1)), (6, 6)), (np.ones((2, 2)), (1, 1))])
def test_bicubic_rejects_bad_inputs(image: np.ndarray, shape: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        bicubic_upsample(image, shape)


def test_nearest_mask_preserves_binary_clear_semantics() -> None:
    mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    upsampled = nearest_upsample_mask(mask, (4, 4))
    assert upsampled.dtype == np.bool_
    assert upsampled.sum() == 8
    assert set(np.unique(upsampled)) == {False, True}


def test_mask_rejects_non_2d_array() -> None:
    with pytest.raises(ValueError, match="2D"):
        nearest_upsample_mask(np.ones((2, 2, 1)), (4, 4))
