"""PROBA-V file discovery, validation, splitting, and safe archive handling."""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

OFFICIAL_RECORD_URL = "https://zenodo.org/records/6327426"
OFFICIAL_ARCHIVE_URL = "https://zenodo.org/api/records/6327426/files/probav_data.zip/content"
OFFICIAL_ARCHIVE_NAME = "probav_data.zip"
OFFICIAL_ARCHIVE_SIZE = 708_416_603
OFFICIAL_ARCHIVE_MD5 = "7101101c7c91eeb5979d472861c1b784"

@dataclass(frozen=True)
class Scene:
    """Files belonging to one PROBA-V scene."""

    scene_id: str
    directory: Path
    hr: Path | None
    hr_mask: Path | None
    lr_frames: tuple[Path, ...]

    def lr_mask(self, frame: Path) -> Path:
        """Return the matching QM file for an LR frame."""
        suffix = frame.stem.removeprefix("LR")
        return frame.with_name(f"QM{suffix}.png")


def _dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        if len(image.getbands()) != 1:
            raise ValueError(f"expected a single-channel grayscale PNG, found mode {image.mode}")
        size = image.size
        image.verify()
        return size


def _has_clear_pixel(path: Path) -> bool:
    with Image.open(path) as image:
        image.load()
        return bool(np.any(np.asarray(image) == 1))


def discover_scenes(data_root: Path, band: str = "NIR", split: str = "train") -> list[Scene]:
    """Find scenes in an extracted ESA archive or prepared subset."""
    band = band.upper()
    if band not in {"NIR", "RED"}:
        raise ValueError("band must be NIR or RED")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    candidates = [data_root / split / band]
    if split == "validation":
        candidates.insert(0, data_root / "validation" / band)
    scene_root = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if scene_root is None:
        raise FileNotFoundError(f"No {split}/{band} directory found under {data_root}")

    scenes: list[Scene] = []
    for directory in sorted(scene_root.glob("imgset*")):
        if not directory.is_dir():
            continue
        lr_frames = tuple(sorted(directory.glob("LR*.png")))
        if not lr_frames:
            continue
        scenes.append(
            Scene(
                scene_id=directory.name,
                directory=directory,
                hr=directory / "HR.png" if (directory / "HR.png").is_file() else None,
                hr_mask=directory / "SM.png" if (directory / "SM.png").is_file() else None,
                lr_frames=lr_frames,
            )
        )
    if not scenes:
        raise FileNotFoundError(f"No imgset scenes with LR*.png files found in {scene_root}")
    return scenes


def inspect_scene(scene: Scene) -> list[str]:
    """Return structural/data issues found in one scene; empty means structurally valid."""
    errors: list[str] = []
    if scene.hr is None:
        errors.append("missing HR.png (not evaluable; likely an unlabeled test scene)")
    if scene.hr_mask is None:
        errors.append("missing SM.png")
    hr_shape: tuple[int, int] | None = None
    if scene.hr is not None:
        try:
            hr_shape = _dimensions(scene.hr)
        except (OSError, ValueError) as exc:
            errors.append(f"unreadable HR.png: {exc}")
    if scene.hr_mask is not None:
        try:
            mask_shape = _dimensions(scene.hr_mask)
            if hr_shape is not None and mask_shape != hr_shape:
                errors.append(f"SM.png shape {mask_shape} does not match HR {hr_shape}")
            if not _has_clear_pixel(scene.hr_mask):
                errors.append("SM.png contains no clear pixels (value 1)")
        except (OSError, ValueError) as exc:
            errors.append(f"unreadable SM.png: {exc}")
    for frame in scene.lr_frames:
        mask = scene.lr_mask(frame)
        if not mask.is_file():
            errors.append(f"missing {mask.name}")
            continue
        try:
            lr_shape = _dimensions(frame)
        except (OSError, ValueError) as exc:
            errors.append(f"unreadable {frame.name}: {exc}")
            continue
        try:
            mask_shape = _dimensions(mask)
            if mask_shape != lr_shape:
                errors.append(f"{mask.name} shape {mask_shape} does not match {frame.name} {lr_shape}")
            if not _has_clear_pixel(mask):
                errors.append(f"{mask.name} contains no clear pixels (value 1)")
        except (OSError, ValueError) as exc:
            errors.append(f"unreadable {mask.name}: {exc}")
        if hr_shape is not None and (hr_shape[0] != lr_shape[0] * 3 or hr_shape[1] != lr_shape[1] * 3):
            errors.append(f"{frame.name} dimensions {lr_shape} do not scale 3x to HR {hr_shape}")
    return errors


def split_scenes(
    scene_ids: Iterable[str], validation_fraction: float = 0.2, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Deterministically split whole scene IDs into train and validation sets."""
    ids = sorted(set(scene_ids))
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if len(ids) < 2:
        raise ValueError("at least two distinct scenes are required for a scene-level split")
    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    val_count = min(len(ids) - 1, max(1, round(len(ids) * validation_fraction)))
    validation = sorted(shuffled[:val_count])
    train = sorted(shuffled[val_count:])
    return train, validation


def prepare_subset(
    data_root: Path,
    output_dir: Path,
    band: str = "NIR",
    scene_count: int = 20,
    validation_fraction: float = 0.2,
    seed: int = 42,
    eligible_scene_ids: Iterable[str] | None = None,
) -> dict[str, list[str]]:
    """Copy a deterministic subset of original scene files into scene-level splits."""
    if scene_count < 2:
        raise ValueError("scene_count must be at least 2")
    source = discover_scenes(data_root, band, "train")
    allowed = set(eligible_scene_ids) if eligible_scene_ids is not None else None
    if allowed is not None:
        candidates = [scene for scene in source if scene.scene_id in allowed]
        if len(candidates) < scene_count:
            raise ValueError(
                f"eligibility report provides {len(candidates)} scenes, fewer than requested {scene_count}"
            )
        selected = random.Random(seed).sample(candidates, k=scene_count)
        changed = {scene.scene_id: inspect_scene(scene) for scene in selected}
        changed = {scene_id: issues for scene_id, issues in changed.items() if issues}
        if changed:
            raise ValueError(f"selected scenes failed post-analysis validation: {changed}")
    else:
        valid = [scene for scene in source if not inspect_scene(scene)]
        if len(valid) < 2:
            raise ValueError(f"need at least two structurally valid scenes; found {len(valid)}")
        # Randomly sample from the complete eligible pool, independently of archive order.
        selected = random.Random(seed).sample(valid, k=min(scene_count, len(valid)))
    selected.sort(key=lambda scene: scene.scene_id)
    train_ids, validation_ids = split_scenes(
        (scene.scene_id for scene in selected), validation_fraction, seed
    )
    by_id = {scene.scene_id: scene for scene in selected}
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    for split_name, ids in (("train", train_ids), ("validation", validation_ids)):
        for scene_id in ids:
            destination = output_dir / split_name / band.upper() / scene_id
            destination.mkdir(parents=True, exist_ok=True)
            for file in by_id[scene_id].directory.iterdir():
                if file.is_file():
                    shutil.copy2(file, destination / file.name)
    return {"train": train_ids, "validation": validation_ids}


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file's MD5 checksum in bounded memory."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(
    destination: Path,
    url: str = OFFICIAL_ARCHIVE_URL,
    expected_md5: str = OFFICIAL_ARCHIVE_MD5,
    expected_size: int | None = OFFICIAL_ARCHIVE_SIZE,
    timeout: int = 30,
) -> Path:
    """Download with HTTP Range resume and validate the archive checksum."""
    if len(expected_md5) != 32 or any(c not in "0123456789abcdefABCDEF" for c in expected_md5):
        raise ValueError("expected_md5 must be a 32-character hexadecimal MD5")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "satvision-ai/0.1"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not download {url}: {exc}. Check network access and retry.") from exc
    with response:
        status = getattr(response, "status", response.getcode())
        append = bool(offset and status == 206)
        if offset and not append:
            offset = 0
        mode = "ab" if append else "wb"
        try:
            with partial.open(mode) as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
        except OSError as exc:
            raise RuntimeError(f"Download interrupted; partial file retained at {partial}: {exc}") from exc
    actual_size = partial.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise RuntimeError(
            f"Downloaded size {actual_size} does not match expected {expected_size}; "
            f"partial file retained at {partial}. Retry to resume."
        )
    actual_md5 = md5_file(partial)
    if actual_md5.lower() != expected_md5.lower():
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"MD5 mismatch for {partial.name}: expected {expected_md5}, got {actual_md5}. "
            "The invalid partial file was removed; verify the URL and trusted checksum."
        )
    os.replace(partial, destination)
    return destination


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """Extract ZIP members after rejecting traversal, symlinks, and existing targets."""
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unsafe path in archive: {member.filename}")
            mode = member.external_attr >> 16
            if mode & 0o170000 == 0o120000:
                raise ValueError(f"symlink in archive is not allowed: {member.filename}")
            target = (base / Path(*path.parts)).resolve()
            if target != base and base not in target.parents:
                raise ValueError(f"archive path escapes destination: {member.filename}")
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing extraction target: {target}")
        for member in members:
            target = (base / Path(*PurePosixPath(member.filename).parts)).resolve()
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
