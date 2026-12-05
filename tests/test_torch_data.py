"""Synthetic temporary-scene tests for manifest-backed PyTorch samples."""

import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image

from satvision_ai.torch_data import ProbaVNIRPatchDataset, make_dataloader


def _write_tiny_manifest(tmp_path, overlap: bool = False):
    data_root = tmp_path / "subset"
    scene_dir = data_root / "train" / "NIR" / "imgset0001"
    scene_dir.mkdir(parents=True)
    lr = np.full((4, 4), 20000, dtype=np.uint16)
    lr[0, 0] = 123
    hr = np.full((12, 12), 19000, dtype=np.uint16)
    lr_mask = np.ones((4, 4), dtype=np.uint8)
    lr_mask[0, 0] = 0
    hr_mask = np.ones((12, 12), dtype=np.uint8)
    arrays = {
        "HR.png": hr,
        "SM.png": hr_mask,
        "LR000.png": lr,
        "QM000.png": lr_mask,
    }
    file_records = []
    for name, array in arrays.items():
        path = scene_dir / name
        Image.fromarray(array).save(path)
        raw = path.read_bytes()
        file_records.append(
            {
                "file": name,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    validation_ids = ["imgset0001"] if overlap else ["imgset0002"]
    manifest = {
        "schema_version": 1,
        "band": "NIR",
        "scene_level_split": True,
        "no_scene_overlap": True,
        "train_scene_ids": ["imgset0001"],
        "validation_scene_ids": validation_ids,
        "scenes": [
            {
                "scene_id": "imgset0001",
                "split": "train",
                "source_path": "train/NIR/imgset0001",
                "files": file_records,
            },
            {
                "scene_id": "imgset0002",
                "split": "validation",
                "source_path": "train/NIR/imgset0002",
                "files": [],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return data_root, manifest_path


def test_dataset_pairs_aligned_patches_normalizes_and_masks(tmp_path) -> None:
    data_root, manifest = _write_tiny_manifest(tmp_path)
    dataset = ProbaVNIRPatchDataset(
        data_root,
        manifest,
        "train",
        patch_size_lr=4,
        min_valid_fraction=0.25,
    )

    sample = dataset[0]

    assert sample["lr"].shape == (1, 4, 4)
    assert sample["hr"].shape == (1, 12, 12)
    assert sample["valid_mask"].shape == (1, 12, 12)
    assert sample["lr_valid_mask"].shape == (1, 4, 4)
    assert sample["valid_mask"].sum().item() == 135
    assert sample["lr_valid_mask"][0, 0, 0].item() is False
    assert sample["lr"][0, 0, 0].item() == pytest.approx(20000 / 65535, abs=1e-6)


def test_dataset_crop_is_reproducible_for_seed_and_epoch(tmp_path) -> None:
    data_root, manifest = _write_tiny_manifest(tmp_path)
    dataset = ProbaVNIRPatchDataset(data_root, manifest, "train", patch_size_lr=2, seed=7)
    first = dataset[0]
    repeated = dataset[0]
    assert first["crop_lr_y"] == repeated["crop_lr_y"]
    assert first["crop_lr_x"] == repeated["crop_lr_x"]
    torch.testing.assert_close(first["hr"], repeated["hr"])
    dataset.set_epoch(1)
    assert dataset.epoch == 1


def test_dataset_rejects_manifest_scene_overlap(tmp_path) -> None:
    data_root, manifest = _write_tiny_manifest(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="overlap"):
        ProbaVNIRPatchDataset(data_root, manifest, "train", verify_hashes=False)


def test_dataset_detects_manifest_hash_mismatch(tmp_path) -> None:
    data_root, manifest = _write_tiny_manifest(tmp_path)
    changed = data_root / "train" / "NIR" / "imgset0001" / "LR000.png"
    Image.fromarray(np.full((4, 4), 42, dtype=np.uint16)).save(changed)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for record in payload["scenes"][0]["files"]:
        if record["file"] == "LR000.png":
            record["size_bytes"] = changed.stat().st_size
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ProbaVNIRPatchDataset(data_root, manifest, "train", patch_size_lr=4)


def test_seeded_dataloader_batches_tensors(tmp_path) -> None:
    data_root, manifest = _write_tiny_manifest(tmp_path)
    dataset = ProbaVNIRPatchDataset(data_root, manifest, "train", patch_size_lr=4)
    loader = make_dataloader(dataset, batch_size=1, shuffle=False, seed=1)

    batch = next(iter(loader))

    assert batch["lr"].shape == (1, 1, 4, 4)
    assert batch["hr"].shape == (1, 1, 12, 12)
    assert batch["valid_mask"].dtype == torch.bool
