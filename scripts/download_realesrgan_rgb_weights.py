"""Download and verify the official compact Real-ESRGAN RGB x4v3 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from satvision_ai.rgb_inference import WEIGHT_SHA256, WEIGHT_SIZE_BYTES, WEIGHT_URL


def download_weights(destination: Path) -> Path:
    """Download from the pinned upstream release; never overwrite an existing file."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing model weights: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=destination.parent)
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    byte_count = 0
    try:
        request = urllib.request.Request(WEIGHT_URL, headers={"User-Agent": "SatVision-AI/0.1"})
        with os.fdopen(fd, "wb") as output:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200:
                    raise RuntimeError(f"upstream returned HTTP {response.status}")
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != WEIGHT_SIZE_BYTES:
                    raise ValueError(f"upstream Content-Length {content_length} differs from pinned size")
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)
            output.flush()
            os.fsync(output.fileno())
        actual_hash = digest.hexdigest()
        if byte_count != WEIGHT_SIZE_BYTES:
            raise ValueError(f"downloaded {byte_count} bytes; expected {WEIGHT_SIZE_BYTES}")
        if actual_hash != WEIGHT_SHA256:
            raise ValueError(f"download SHA-256 mismatch: expected {WEIGHT_SHA256}, got {actual_hash}")
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing model weights: {destination}")
        temp_path.rename(destination)
        return destination
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/realesrgan/realesr-general-x4v3.pth"),
    )
    args = parser.parse_args()
    result = download_weights(args.output)
    print(f"Downloaded verified {result} ({result.stat().st_size} bytes, SHA-256 {WEIGHT_SHA256})")


if __name__ == "__main__":
    main()
