"""Manifest-backed PyTorch data loading for PROBA-V NIR SR."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from satvision_ai.evaluation import read_png
from satvision_ai.interpolation import nearest_upsample_mask
from satvision_ai.normalization import UINT16_MAX, normalize_dn
from satvision_ai.probav import Scene, discover_scenes, inspect_scene


@dataclass(frozen=True)
class _Observation:
    """Paths for one LR observation and its matching HR reference/masks."""

    scene_id: str
    lr_path: Path
    lr_mask_path: Path
    hr_path: Path
    hr_mask_path: Path


class ProbaVNIRPatchDataset(Dataset[dict[str, Any]]):
    """Load LR/HR pairs from the manifest's scene-level split.

    Training samples use deterministic random crops in LR-grid coordinates;
    the corresponding HR and valid-mask crops use the exact nominal 3x
    coordinate mapping. Validation samples are full scenes. The LR mask is
    projected using the same nearest-neighbor helper as Task 004.
    """

    def __init__(
        self,
        data_root: Path,
        manifest_path: Path,
        split: str,
        patch_size_lr: int | None = 32,
        seed: int = 42,
        scale: float = UINT16_MAX,
        min_valid_fraction: float = 0.25,
        verify_hashes: bool = True,
        max_patch_attempts: int = 64,
    ) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'")
        if patch_size_lr is not None and patch_size_lr <= 0:
            raise ValueError("patch_size_lr must be positive or None")
        if not 0.0 < min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in (0, 1]")
        if max_patch_attempts <= 0:
            raise ValueError("max_patch_attempts must be positive")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("normalization scale must be finite and positive")

        self.data_root = Path(data_root)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.patch_size_lr = patch_size_lr if split == "train" else None
        self.seed = int(seed)
        self.scale = float(scale)
        self.min_valid_fraction = float(min_valid_fraction)
        self.max_patch_attempts = max_patch_attempts
        self.epoch = 0

        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise FileNotFoundError(f"cannot read dataset manifest {self.manifest_path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"dataset manifest is not valid JSON: {self.manifest_path}") from exc
        self.scene_ids = self._validate_manifest(manifest, split)
        entries = {entry["scene_id"]: entry for entry in manifest["scenes"]}

        scenes = discover_scenes(self.data_root, "NIR", split)
        found = {scene.scene_id: scene for scene in scenes}
        missing = [scene_id for scene_id in self.scene_ids if scene_id not in found]
        if missing:
            raise FileNotFoundError(
                f"manifest {split} scene(s) missing under {self.data_root}: {', '.join(missing)}"
            )

        observations: list[_Observation] = []
        self.skipped_no_valid_observation: list[str] = []
        for scene_id in self.scene_ids:
            scene = found[scene_id]
            issues = inspect_scene(scene)
            if issues:
                raise ValueError(f"invalid manifest scene {scene_id}: {'; '.join(issues)}")
            entry = entries[scene_id]
            self._verify_entry_files(scene, entry, verify_hashes)
            assert scene.hr is not None and scene.hr_mask is not None
            hr = read_png(scene.hr)
            hr_mask = read_png(scene.hr_mask)
            if hr.dtype != np.uint16:
                raise ValueError(f"expected uint16 HR values for {scene_id}, got {hr.dtype}")
            self._check_mask(hr_mask, f"{scene_id}/SM.png")
            for lr_path in scene.lr_frames:
                lr = read_png(lr_path)
                lr_mask_path = scene.lr_mask(lr_path)
                lr_mask = read_png(lr_mask_path)
                if lr.dtype != np.uint16:
                    raise ValueError(f"expected uint16 LR values for {scene_id}/{lr_path.name}, got {lr.dtype}")
                self._check_mask(lr_mask, f"{scene_id}/{lr_mask_path.name}")
                valid = (hr_mask == 1) & nearest_upsample_mask(lr_mask, hr.shape)
                if not valid.any():
                    self.skipped_no_valid_observation.append(f"{scene_id}/{lr_path.name}")
                    continue
                observations.append(
                    _Observation(scene_id, lr_path, lr_mask_path, scene.hr, scene.hr_mask)
                )
        if not observations:
            raise ValueError(f"no {split} LR observations have any joint valid pixels")
        self._observations = tuple(observations)

    @staticmethod
    def _validate_manifest(manifest: dict[str, Any], split: str) -> list[str]:
        """Validate the manifest's split contract and return its exact scene IDs."""
        if manifest.get("band") != "NIR":
            raise ValueError("the PyTorch SR dataset currently supports the manifest's NIR band only")
        if manifest.get("no_scene_overlap") is not True or manifest.get("scene_level_split") is not True:
            raise ValueError("manifest must declare a non-overlapping scene-level split")
        train_ids = manifest.get("train_scene_ids")
        validation_ids = manifest.get("validation_scene_ids")
        if not isinstance(train_ids, list) or not isinstance(validation_ids, list):
            raise TypeError("manifest is missing train_scene_ids or validation_scene_ids lists")
        if set(train_ids) & set(validation_ids):
            raise ValueError("manifest train and validation scene IDs overlap")
        if len(train_ids) != len(set(train_ids)) or len(validation_ids) != len(set(validation_ids)):
            raise ValueError("manifest contains duplicate scene IDs")
        scenes = manifest.get("scenes")
        if not isinstance(scenes, list):
            raise TypeError("manifest is missing its scenes list")
        entries: dict[str, dict[str, Any]] = {}
        for entry in scenes:
            if not isinstance(entry, dict) or not isinstance(entry.get("scene_id"), str):
                raise TypeError("manifest contains an invalid scene entry")
            if entry["scene_id"] in entries:
                raise ValueError(f"manifest repeats scene {entry['scene_id']}")
            entries[entry["scene_id"]] = entry
        expected = train_ids if split == "train" else validation_ids
        for scene_id in expected:
            entry = entries.get(scene_id)
            if entry is None or entry.get("split") != split:
                raise ValueError(f"manifest scene {scene_id} is not recorded in the {split} split")
        return sorted(expected)

    @staticmethod
    def _check_mask(mask: np.ndarray, label: str) -> None:
        """Require clear/masked quality maps to use exactly binary 0/1 values."""
        values = np.unique(mask)
        if not np.isin(values, (0, 1)).all():
            raise ValueError(f"quality mask {label} must contain only 0 and 1, got {values.tolist()}")

    @staticmethod
    def _verify_entry_files(scene: Scene, entry: dict[str, Any], verify_hashes: bool) -> None:
        """Ensure all manifest-listed scene files are safe and match their hashes."""
        records = entry.get("files")
        if not isinstance(records, list):
            raise TypeError(f"manifest scene {scene.scene_id} has no file records")
        expected_names = {"HR.png", "SM.png"}
        for frame in scene.lr_frames:
            expected_names.update((frame.name, scene.lr_mask(frame).name))
        declared_names = {record.get("file") for record in records if isinstance(record, dict)}
        missing_names = sorted(expected_names - declared_names)
        if missing_names:
            raise ValueError(
                f"manifest scene {scene.scene_id} omits required files: {', '.join(missing_names)}"
            )
        root = scene.directory.resolve()
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("file"), str):
                raise TypeError(f"manifest scene {scene.scene_id} has an invalid file record")
            name = record["file"]
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"unsafe manifest filename in scene {scene.scene_id}: {name!r}")
            path = scene.directory / name
            if not path.is_file() or root not in path.resolve().parents:
                raise FileNotFoundError(f"manifest-listed file is missing or unsafe: {path}")
            if path.stat().st_size != record.get("size_bytes"):
                raise ValueError(f"manifest file size mismatch: {path}")
            if verify_hashes:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != record.get("sha256"):
                    raise ValueError(f"manifest SHA-256 mismatch: {path}")

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used for per-observation deterministic crop selection."""
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._observations)

    def _patch_origin(self, valid: np.ndarray, index: int) -> tuple[int, int, int]:
        """Choose a reproducible crop meeting the configured valid-pixel floor."""
        patch = self.patch_size_lr
        if patch is None:
            return 0, 0, valid.shape[0] // 3
        scale = 3
        height_lr, width_lr = valid.shape[0] // scale, valid.shape[1] // scale
        if patch > min(height_lr, width_lr):
            raise ValueError(f"LR patch size {patch} exceeds image dimensions {(height_lr, width_lr)}")
        max_y, max_x = height_lr - patch, width_lr - patch
        generator = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        candidates: list[tuple[float, int, int]] = []

        def consider(y: int, x: int) -> float:
            y_hr, x_hr = y * scale, x * scale
            crop = valid[y_hr : y_hr + patch * scale, x_hr : x_hr + patch * scale]
            fraction = float(crop.mean())
            candidates.append((fraction, y, x))
            return fraction

        for _ in range(self.max_patch_attempts):
            y = int(generator.integers(0, max_y + 1))
            x = int(generator.integers(0, max_x + 1))
            if consider(y, x) >= self.min_valid_fraction:
                return y, x, patch

        # Deterministic coarse scan prevents random rejection when usable crops exist.
        stride = max(1, patch // 4)
        y_positions = list(range(0, max_y + 1, stride))
        x_positions = list(range(0, max_x + 1, stride))
        if not y_positions or y_positions[-1] != max_y:
            y_positions.append(max_y)
        if not x_positions or x_positions[-1] != max_x:
            x_positions.append(max_x)
        for y in y_positions:
            for x in x_positions:
                fraction = consider(y, x)
                if fraction >= self.min_valid_fraction:
                    return y, x, patch
        best = max(candidates, default=(0.0, 0, 0))
        raise ValueError(
            f"no {patch}x{patch} LR patch has {self.min_valid_fraction:.1%} valid HR pixels; "
            f"best checked coverage was {best[0]:.1%}"
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        observation = self._observations[index]
        lr = read_png(observation.lr_path)
        hr = read_png(observation.hr_path)
        lr_mask = read_png(observation.lr_mask_path)
        hr_mask = read_png(observation.hr_mask_path)
        valid = (hr_mask == 1) & nearest_upsample_mask(lr_mask, hr.shape)
        if hr.shape != (lr.shape[0] * 3, lr.shape[1] * 3):
            raise ValueError(f"scene {observation.scene_id} no longer has the nominal 3x grid relation")

        y, x, patch_height = self._patch_origin(valid, index)
        if self.patch_size_lr is None:
            lr_crop, hr_crop, mask_crop = lr, hr, valid
        else:
            patch = self.patch_size_lr
            lr_crop = lr[y : y + patch, x : x + patch]
            lr_mask_crop = lr_mask[y : y + patch, x : x + patch]
            y_hr, x_hr = y * 3, x * 3
            hr_crop = hr[y_hr : y_hr + patch * 3, x_hr : x_hr + patch * 3]
            mask_crop = valid[y_hr : y_hr + patch * 3, x_hr : x_hr + patch * 3]
        if self.patch_size_lr is None:
            lr_mask_crop = lr_mask
        clear_lr = lr_mask_crop == 1
        if not clear_lr.any():
            raise ValueError(f"sample {observation.scene_id}/{observation.lr_path.name} has no clear LR pixels")
        # Replace masked input DN values by a patch-local clear-pixel median;
        # the validity mask remains separate and the source PNG is untouched.
        lr_input = lr_crop.copy()
        lr_fill = lr_input.dtype.type(np.rint(np.median(lr_input[clear_lr])))
        lr_input[~clear_lr] = lr_fill
        if lr_crop.shape[0] * 3 != hr_crop.shape[0] or lr_crop.shape[1] * 3 != hr_crop.shape[1]:
            raise RuntimeError("paired LR/HR patch shapes lost their 3x correspondence")

        lr_tensor = torch.from_numpy(np.ascontiguousarray(normalize_dn(lr_input, self.scale)[None]))
        hr_tensor = torch.from_numpy(np.ascontiguousarray(normalize_dn(hr_crop, self.scale)[None]))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_crop[None], dtype=np.bool_))
        lr_mask_tensor = torch.from_numpy(np.ascontiguousarray(clear_lr[None], dtype=np.bool_))
        return {
            "lr": lr_tensor,
            "hr": hr_tensor,
            "valid_mask": mask_tensor,
            "lr_valid_mask": lr_mask_tensor,
            "scene_id": observation.scene_id,
            "lr_frame": observation.lr_path.name,
            "crop_lr_y": y,
            "crop_lr_x": x,
            "crop_lr_size": patch_height,
        }


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy/Python worker RNGs from PyTorch's per-worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def make_dataloader(
    dataset: ProbaVNIRPatchDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[dict[str, Any]]:
    """Create a seeded DataLoader; zero workers is suitable for Windows smoke runs."""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=False,
    )
