"""Bounded upload staging, format sniffing, and root-confined file cleanup."""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO


class InvalidImageUpload(ValueError):
    """Upload bytes are not one of the explicitly supported raster formats."""


def extension_from_signature(header: bytes) -> str:
    """Infer an allowed extension from file content, not the client filename."""
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
        return ".tif"
    raise InvalidImageUpload("supported uploads are PNG, JPEG, TIFF and GeoTIFF")


def stage_upload(stream: BinaryIO, staging_root: Path, max_bytes: int) -> tuple[Path, int]:
    """Copy an upload stream to an exclusive server-named staging path."""
    staging_root.mkdir(parents=True, exist_ok=True)
    stream.seek(0)
    header = stream.read(16)
    extension = extension_from_signature(header)
    stream.seek(0)
    staged = staging_root / f".upload-{uuid.uuid4().hex}{extension}"
    count = 0
    try:
        with staged.open("xb") as target:
            while chunk := stream.read(1024 * 1024):
                count += len(chunk)
                if count > max_bytes:
                    raise InvalidImageUpload(f"image exceeds the {max_bytes}-byte upload limit")
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    if count == 0:
        staged.unlink(missing_ok=True)
        raise InvalidImageUpload("uploaded image is empty")
    return staged, count


def move_no_overwrite(source: Path, destination: Path) -> None:
    """Move one server-generated file to a new destination without replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as original:
            shutil.copyfileobj(original, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    source.unlink()


def confined_path(root: Path, candidate: str | Path) -> Path:
    """Resolve an internal path and ensure it remains beneath the storage root."""
    root_resolved = root.resolve()
    path = Path(candidate).resolve()
    if path == root_resolved or root_resolved not in path.parents:
        raise ValueError("stored resource path is outside the configured data directory")
    return path


def remove_stale_staging(staging_root: Path, ttl_seconds: int) -> int:
    """Remove old staged upload files left by a crashed request."""
    if not staging_root.exists():
        return 0
    cutoff = time.time() - ttl_seconds
    removed = 0
    for candidate in staging_root.glob(".upload-*"):
        try:
            if candidate.is_file() and candidate.stat().st_mtime < cutoff:
                candidate.unlink()
                removed += 1
        except OSError:
            continue
    return removed
