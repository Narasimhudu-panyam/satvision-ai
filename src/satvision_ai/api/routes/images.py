"""Upload and inspect supported local image resources."""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from satvision_ai.api.dependencies import Services, get_services, require_resource_token
from satvision_ai.api.files import (
    InvalidImageUpload,
    confined_path,
    move_no_overwrite,
    stage_upload,
)
from satvision_ai.api.previews import create_display_preview
from satvision_ai.api.schemas import ImageInfoResponse, ImageUploadResponse
from satvision_ai.api.security import issue_token, token_digest
from satvision_ai.api.store import ResourceNotFound
from satvision_ai.image_inspection import ImageInspection, RasterBackendUnavailable, inspect_image

router = APIRouter(prefix="/images", tags=["images"])

_PATH_VALUE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|file://|(?:^|\s)/(?:[^/\s]+/)+)", re.IGNORECASE)


def _public_inspection(info: ImageInspection) -> dict[str, object]:
    """Remove the local source path and expose only useful, bounded metadata tags."""
    result = info.to_dict()
    result.pop("path", None)
    safe_metadata: dict[str, str] = {}
    for raw_key, raw_value in result.get("metadata", {}).items():
        key = str(raw_key)
        lowered = key.lower()
        if not any(part in lowered for part in ("spectral", "band", "sensor", "satellite", "instrument", "platform", "area_or_point")):
            continue
        value = str(raw_value).strip()
        if len(value) > 256 or _PATH_VALUE.search(value):
            continue
        safe_metadata[key] = value
    result["metadata"] = safe_metadata
    return result


@router.post("/upload", response_model=ImageUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_image(
    file: Annotated[UploadFile, File()],
    services: Annotated[Services, Depends(get_services)],
) -> ImageUploadResponse:
    image_id = str(uuid.uuid4())
    staged: Path | None = None
    stored: Path | None = None
    registered = False
    try:
        staged, file_size = await asyncio.to_thread(
            stage_upload,
            file.file,
            services.settings.staging_root,
            services.settings.max_upload_bytes,
        )
        inspection = await asyncio.to_thread(
            inspect_image,
            staged,
            max_file_bytes=services.settings.max_upload_bytes,
            max_pixels=services.settings.max_pixels,
            max_bands=services.settings.max_bands,
        )
        stored = services.settings.upload_root / f"{image_id}{staged.suffix.lower()}"
        move_no_overwrite(staged, stored)
        staged = None
        safe_inspection = _public_inspection(inspection)
        token = issue_token()
        services.store.create_image(
            image_id,
            stored,
            safe_inspection,
            token_digest(token),
            file_size,
        )
        registered = True
        return ImageUploadResponse(
            image_id=image_id,
            access_token=token,
            inspection=safe_inspection,
        )
    except InvalidImageUpload as exc:
        raise HTTPException(status_code=413 if "exceeds" in str(exc) else 415, detail=str(exc)) from exc
    except RasterBackendUnavailable as exc:
        raise HTTPException(status_code=415, detail="TIFF support is unavailable in this installation") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=415, detail="uploaded content is not a supported valid image") from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
        await file.close()
        if stored is not None and not registered:
            stored.unlink(missing_ok=True)


@router.get("/{image_id}", response_model=ImageInfoResponse)
def get_image(
    image_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> ImageInfoResponse:
    try:
        image = services.store.authorized_image(image_id, token)
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="image not found") from exc
    if not Path(image["file_path"]).is_file():
        raise HTTPException(status_code=404, detail="image data is unavailable")
    return ImageInfoResponse(
        image_id=image_id,
        inspection=image["inspection"],
        uploaded_at=image["uploaded_at"],
        file_size_bytes=image["file_size_bytes"],
    )


@router.get("/{image_id}/preview")
def get_image_preview(
    image_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> FileResponse:
    """Return a temporary display derivative of an authorized uploaded source."""
    try:
        image = services.store.authorized_image(image_id, token)
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="image not found") from exc
    try:
        source = confined_path(services.settings.data_root, image["file_path"])
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="image data is unavailable") from exc
    if not source.is_file():
        raise HTTPException(status_code=404, detail="image data is unavailable")

    preview_path = services.settings.preview_root / f"source-{uuid.uuid4().hex}.jpg"
    try:
        create_display_preview(source, preview_path)
    except (OSError, RuntimeError, ValueError) as exc:
        preview_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=415,
            detail="a browser preview could not be created for this image",
        ) from exc
    return FileResponse(
        preview_path,
        media_type="image/jpeg",
        filename=f"satvision-{image_id}-source-preview.jpg",
        headers={
            "X-Satvision-Preview": "display-only; 8-bit derivative; source unchanged",
        },
        background=BackgroundTask(preview_path.unlink, missing_ok=True),
    )
