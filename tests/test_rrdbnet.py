"""Synthetic shape/finite-value tests; these are not training results."""

import pytest
import torch

from satvision_ai.models.rrdbnet import (
    RRDB,
    ResidualDenseBlock,
    RRDBNet,
    RRDBNetConfig,
    count_parameters,
)


def test_rdb_and_rrdb_preserve_feature_shape() -> None:
    inputs = torch.rand(2, 8, 12, 12)
    rdb = ResidualDenseBlock(num_features=8, growth_channels=4)
    rrdb = RRDB(num_features=8, growth_channels=4)

    assert rdb(inputs).shape == inputs.shape
    assert rrdb(inputs).shape == inputs.shape


def test_rrdbnet_cpu_forward_contract_128_to_384() -> None:
    model = RRDBNet().eval()
    inputs = torch.rand(1, 1, 128, 128)

    with torch.inference_mode():
        output = model(inputs)

    assert output.shape == (1, 1, 384, 384)
    assert torch.isfinite(output).all()
    assert count_parameters(model) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch CUDA device is unavailable")
def test_rrdbnet_cuda_forward_contract_128_to_384() -> None:
    model = RRDBNet().cuda().eval()
    inputs = torch.rand(1, 1, 128, 128, device="cuda")

    with torch.inference_mode():
        output = model(inputs)
    torch.cuda.synchronize()

    assert output.shape == (1, 1, 384, 384)
    assert torch.isfinite(output).all()


def test_pixelshuffle_scale_is_configurable() -> None:
    config = RRDBNetConfig(
        num_features=4,
        growth_channels=2,
        num_rrdb_blocks=1,
        scale_factor=2,
    )
    model = RRDBNet(config).eval()
    with torch.inference_mode():
        output = model(torch.rand(1, 1, 8, 8))

    assert output.shape == (1, 1, 16, 16)


def test_rrdbnet_rejects_wrong_input_rank_or_channels() -> None:
    model = RRDBNet()
    with pytest.raises(ValueError, match=r"\[B,C,H,W\]"):
        model(torch.rand(1, 128, 128))
    with pytest.raises(ValueError, match="input channel"):
        model(torch.rand(1, 3, 8, 8))


def test_model_config_rejects_nonpositive_width() -> None:
    with pytest.raises(ValueError, match="num_features"):
        RRDBNetConfig(num_features=0)
