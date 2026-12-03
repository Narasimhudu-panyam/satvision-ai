"""Download and safely extract the official ESA PROBA-V competition archive."""

from __future__ import annotations

import argparse
from pathlib import Path

from satvision_ai.probav import (
    OFFICIAL_ARCHIVE_MD5,
    OFFICIAL_ARCHIVE_NAME,
    OFFICIAL_ARCHIVE_SIZE,
    OFFICIAL_ARCHIVE_URL,
    download_archive,
    safe_extract_zip,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=Path("data/downloads"))
    parser.add_argument("--extract-dir", type=Path, default=Path("data/raw/probav"))
    parser.add_argument("--url", default=OFFICIAL_ARCHIVE_URL)
    parser.add_argument("--md5", default=OFFICIAL_ARCHIVE_MD5)
    parser.add_argument("--size", type=int, default=OFFICIAL_ARCHIVE_SIZE)
    args = parser.parse_args()
    archive = args.download_dir / OFFICIAL_ARCHIVE_NAME
    try:
        if archive.exists():
            from satvision_ai.probav import md5_file

            checksum = md5_file(archive)
            if checksum.lower() != args.md5.lower() or (args.size and archive.stat().st_size != args.size):
                raise ValueError(
                    f"existing archive failed validation ({archive}); move it away and rerun download"
                )
            print(f"Using verified archive: {archive}")
        else:
            download_archive(archive, args.url, args.md5, args.size or None)
            print(f"Downloaded and verified: {archive}")
        safe_extract_zip(archive, args.extract_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Dataset download/extraction failed: {exc}\n")
    print(f"Extracted archive to: {args.extract_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
