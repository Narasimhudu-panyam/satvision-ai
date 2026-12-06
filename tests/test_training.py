"""Synthetic unit tests for normalization, masked loss and checkpoint restore."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from satvision_ai.losses import masked_l1_loss
from satvision_ai.models.rrdbnet import RRDBNet, RRDBNetConfig
from satvision_ai.normalization import denormalize_tensor, normalize_dn
from satvision_ai.training import TrainingConfig, load_checkpoint, save_checkpoint, train_model


class _TinyTrainDataset(Dataset):
    def __init__(self) -> None:
        self.scene_ids = ["synthetic-train"]

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        if index != 0:
            raise IndexError(index)
        lr = torch.full((1, 4, 4), 0.25)
        hr = torch.nn.functional.interpolate(lr.unsqueeze(0), scale_factor=3, mode="nearest")[0]
        return {
            "lr": lr,
            "hr": hr,
            "valid_mask": torch.ones((1, 12, 12), dtype=torch.bool),
            "scene_id": "synthetic-train",
            "lr_frame": "synthetic.png",
        }


def test_dn_normalization_is_reversible_without_14_bit_clipping() -> None:
    values = np.array([[0, 16384, 17376, 65535]], dtype=np.uint16)
    normalized = normalize_dn(values)
    restored = denormalize_tensor(torch.from_numpy(normalized)).numpy()

    np.testing.assert_allclose(restored, values, atol=0.003, rtol=0)
    assert normalized[0, 2] > 0.25


def test_dn_normalization_rejects_out_of_range_without_clipping() -> None:
    with pytest.raises(ValueError, match="must lie"):
        normalize_dn(np.array([65536], dtype=np.uint32))


def test_masked_l1_ignores_invalid_values_and_gradients() -> None:
    prediction = torch.tensor([[[[1.0, 100.0]]]], requires_grad=True)
    reference = torch.zeros_like(prediction)
    valid = torch.tensor([[[[True, False]]]])

    loss = masked_l1_loss(prediction, reference, valid)
    loss.backward()

    assert loss.item() == 1.0
    assert prediction.grad[0, 0, 0, 0].item() == 1.0
    assert prediction.grad[0, 0, 0, 1].item() == 0.0


def test_masked_l1_rejects_empty_or_mismatched_mask() -> None:
    image = torch.zeros((1, 1, 2, 2))
    with pytest.raises(ValueError, match="no valid pixels"):
        masked_l1_loss(image, image, torch.zeros_like(image, dtype=torch.bool))
    with pytest.raises(ValueError, match="identical shapes"):
        masked_l1_loss(image, image, torch.ones((1, 1, 1, 2), dtype=torch.bool))


def test_checkpoint_round_trip_restores_weights_and_optimizer(tmp_path) -> None:
    config = RRDBNetConfig(num_features=4, growth_channels=2, num_rrdb_blocks=1)
    model = RRDBNet(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    sample = torch.rand(1, 1, 8, 8)
    model(sample).sum().backward()
    optimizer.step()
    path = tmp_path / "weights.pt"
    save_checkpoint(path, model, optimizer, scaler, 1, 1, TrainingConfig(epochs=1))

    restored = RRDBNet(config)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
    loaded_scaler = torch.amp.GradScaler("cuda", enabled=False)
    payload = load_checkpoint(path, restored, torch.device("cpu"), restored_optimizer, loaded_scaler)

    assert payload["global_step"] == 1
    assert restored_optimizer.state
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(expected, actual)


def test_training_logs_each_epoch_and_saves_configured_resumable_snapshots(tmp_path) -> None:
    torch.manual_seed(3)
    loader = DataLoader(_TinyTrainDataset(), batch_size=1, generator=torch.Generator().manual_seed(3))
    model_config = RRDBNetConfig(num_features=4, growth_channels=2, num_rrdb_blocks=1)
    model = RRDBNet(model_config)
    config = TrainingConfig(
        epochs=3,
        batch_size=1,
        gradient_accumulation_steps=1,
        mixed_precision=False,
        seed=3,
        device="cpu",
        checkpoint_every_epochs=2,
        keep_epoch_snapshots=True,
    )
    checkpoint = tmp_path / "latest.pt"
    log = tmp_path / "training.jsonl"

    result = train_model(model, loader, config, checkpoint, log)

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    epoch_two = torch.load(tmp_path / "latest_epoch_0002.pt", map_location="cpu", weights_only=True)
    final_snapshot = torch.load(tmp_path / "latest_epoch_0003.pt", map_location="cpu", weights_only=True)
    latest = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert [record["epoch"] for record in records] == [1, 2, 3]
    assert all("learning_rate" in record and "epoch_elapsed_seconds" in record for record in records)
    assert epoch_two["epoch"] == 2
    assert final_snapshot["epoch"] == latest["epoch"] == 3
    assert result["epochs_completed"] == 3
