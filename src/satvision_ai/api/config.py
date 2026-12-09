"""Environment-backed API configuration with safe local defaults."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name)
    if raw is None:
        return default
    try:
        result = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be greater than zero")
    return result


@dataclass(frozen=True)
class Settings:
    """Runtime paths and request limits; local paths never go to API responses."""

    project_root: Path
    data_root: Path
    max_upload_bytes: int = 100 * 1024 * 1024
    max_output_bytes: int = 1024 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_bands: int = 32
    max_output_pixels: int = 80_000_000
    queue_size: int = 8
    temp_ttl_seconds: int = 24 * 60 * 60
    cors_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )

    @property
    def upload_root(self) -> Path:
        return self.data_root / "uploads"

    @property
    def staging_root(self) -> Path:
        return self.data_root / "staging"

    @property
    def output_root(self) -> Path:
        return self.data_root / "outputs"

    @property
    def preview_root(self) -> Path:
        return self.data_root / "previews"

    @property
    def database_path(self) -> Path:
        return self.data_root / "jobs.sqlite3"

    @property
    def max_request_bytes(self) -> int:
        # Allows bounded multipart headers and fields in addition to the file.
        return self.max_upload_bytes + 2 * 1024 * 1024

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Load settings without requiring dotenv or another configuration package."""
        values = os.environ if environ is None else environ
        root_value = values.get("SATVISION_API_DATA_DIR", "data/api")
        root_path = Path(root_value).expanduser()
        data_root = root_path if root_path.is_absolute() else PROJECT_ROOT / root_path
        cors_raw = values.get(
            "SATVISION_API_CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        )
        origins = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip())
        return cls(
            project_root=PROJECT_ROOT,
            data_root=data_root.resolve(),
            max_upload_bytes=_positive_int(
                values, "SATVISION_API_MAX_UPLOAD_BYTES", 100 * 1024 * 1024
            ),
            max_output_bytes=_positive_int(
                values, "SATVISION_API_MAX_OUTPUT_BYTES", 1024 * 1024 * 1024
            ),
            max_pixels=_positive_int(values, "SATVISION_API_MAX_PIXELS", 40_000_000),
            max_bands=_positive_int(values, "SATVISION_API_MAX_BANDS", 32),
            max_output_pixels=_positive_int(
                values, "SATVISION_API_MAX_OUTPUT_PIXELS", 80_000_000
            ),
            queue_size=_positive_int(values, "SATVISION_API_QUEUE_SIZE", 8),
            temp_ttl_seconds=_positive_int(
                values, "SATVISION_API_TEMP_TTL_SECONDS", 24 * 60 * 60
            ),
            cors_origins=origins,
        )
