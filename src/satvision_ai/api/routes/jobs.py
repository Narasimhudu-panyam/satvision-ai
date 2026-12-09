"""Queue image processing and manage authorized job resources."""

from __future__ import annotations

import asyncio
import mimetypes
import uuid
from pathlib import Path
from typing import Annotated, Any

import torch
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import FileResponse

from satvision_ai.api.dependencies import Services, get_services, require_resource_token
from satvision_ai.api.files import confined_path
from satvision_ai.api.schemas import (
    EnhanceRequest,
    HistoryResponse,
    JobAcceptedResponse,
    JobResponse,
)
from satvision_ai.api.store import ResourceNotFound
from satvision_ai.api.worker import JobWorker
from satvision_ai.image_inspection import inspect_image
from satvision_ai.unified_processing import route_model

router = APIRouter(tags=["jobs"])


def _public_job(job: dict[str, Any]) -> JobResponse:
    return JobResponse(
        job_id=job["job_id"],
        image_id=job["image_id"],
        status=job["status"],
        created_at=job["created_at"],
        updated_at=job["updated_at"],
        request=job["request"],
        result=job["result"],
        error=job["error"],
    )


@router.post("/enhance", response_model=JobAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def enhance(
    request: EnhanceRequest,
    response: Response,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
    reference_token: Annotated[str | None, Header(alias="X-Reference-Token")] = None,
) -> JobAcceptedResponse:
    worker: JobWorker = services.worker
    if worker.queue.full():
        raise HTTPException(
            status_code=503,
            detail="processing queue is full; retry later",
            headers={"Retry-After": "2"},
        )
    try:
        image = services.store.authorized_image(request.image_id, token)
        input_path = confined_path(services.settings.data_root, image["file_path"])
        if not input_path.is_file():
            raise ResourceNotFound
        reference_image = None
        if request.reference_image_id:
            if not request.confirm_reference_pairing:
                raise HTTPException(
                    status_code=422,
                    detail="confirm that the reference is paired and aligned to the output grid",
                )
            if not reference_token:
                raise HTTPException(status_code=401, detail="X-Reference-Token is required")
            reference_image = services.store.authorized_image(
                request.reference_image_id,
                reference_token,
            )
            if not Path(reference_image["file_path"]).is_file():
                raise ResourceNotFound
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="image not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="image not found") from exc

    if request.device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(status_code=422, detail="CUDA is unavailable in this environment")

    try:
        inspection = await asyncio.to_thread(
            inspect_image,
            input_path,
            max_file_bytes=services.settings.max_upload_bytes,
            max_pixels=services.settings.max_pixels,
            max_bands=services.settings.max_bands,
        )
        output_pixels = inspection.width * inspection.height * request.scale**2
        if output_pixels > services.settings.max_output_pixels:
            raise HTTPException(
                status_code=413,
                detail="requested output exceeds the configured pixel limit",
            )
        if reference_image is not None:
            reference_path = confined_path(
                services.settings.data_root,
                reference_image["file_path"],
            )
            reference_inspection = await asyncio.to_thread(
                inspect_image,
                reference_path,
                max_file_bytes=services.settings.max_upload_bytes,
                max_pixels=services.settings.max_pixels,
                max_bands=services.settings.max_bands,
            )
            expected_shape = (inspection.width * request.scale, inspection.height * request.scale)
            if (
                (reference_inspection.width, reference_inspection.height) != expected_shape
                or reference_inspection.channel_count != inspection.channel_count
            ):
                raise HTTPException(
                    status_code=422,
                    detail="reference dimensions and channel count must match the requested output",
                )
        await asyncio.to_thread(
            route_model,
            inspection,
            scale=request.scale,
            model=request.model,
            confirm_nir=request.confirm_nir,
            registry=services.registry,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="requested model and scale are incompatible with this image or unavailable",
        ) from exc

    job_id = str(uuid.uuid4())
    suffix = input_path.suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    output_path = services.settings.output_root / f"{job_id}{suffix}"
    preview_path = services.settings.preview_root / f"{job_id}.jpg"
    payload = request.model_dump(mode="json")
    try:
        services.store.create_job(
            job_id,
            image,
            payload,
            output_path,
            preview_path,
        )
        worker.enqueue(job_id)
    except asyncio.QueueFull as exc:
        services.store.update_job(job_id, "failed", error="processing queue is full")
        raise HTTPException(status_code=503, detail="processing queue is full; retry later") from exc
    except Exception:
        try:
            services.store.get_job_internal(job_id)
        except ResourceNotFound:
            pass
        else:
            services.store.update_job(job_id, "failed", error="job could not be queued")
        raise

    queue_position = worker.queue_depth
    response.headers["Location"] = f"/api/v1/jobs/{job_id}"
    return JobAcceptedResponse(job_id=job_id, status="queued", queue_position=queue_position)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> JobResponse:
    try:
        job = services.store.get_authorized_job(job_id, token)
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    return _public_job(job)


@router.get("/jobs/{job_id}/download")
def download_job(
    job_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> FileResponse:
    job = _require_completed_job(services, job_id, token)
    path = _job_file(services, job["output_path"])
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=content_type, filename=f"satvision-{job_id}{path.suffix}")


@router.get("/jobs/{job_id}/preview")
def preview_job(
    job_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> FileResponse:
    job = _require_completed_job(services, job_id, token)
    path = _job_file(services, job["preview_path"])
    return FileResponse(
        path,
        media_type="image/jpeg",
        filename=f"satvision-{job_id}-preview.jpg",
        headers={"X-Satvision-Preview": "display-only; 8-bit derivative"},
    )


@router.get("/history", response_model=HistoryResponse)
def history(
    *,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> HistoryResponse:
    jobs, total = services.store.history(token, limit, offset)
    return HistoryResponse(
        items=[_public_job(job) for job in jobs],
        limit=limit,
        offset=offset,
        total=total,
    )


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(
    job_id: str,
    token: Annotated[str, Depends(require_resource_token)],
    services: Annotated[Services, Depends(get_services)],
) -> Response:
    try:
        existing = services.store.get_authorized_job(job_id, token)
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    if existing["status"] in {"queued", "processing"}:
        raise HTTPException(status_code=409, detail="queued or processing jobs cannot be deleted")
    job = services.store.delete_authorized_job(job_id, token)
    for stored_path in (job["output_path"], job["preview_path"]):
        try:
            _job_file(services, stored_path).unlink(missing_ok=True)
        except HTTPException:
            continue
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _require_completed_job(services: Services, job_id: str, token: str) -> dict[str, Any]:
    try:
        job = services.store.get_authorized_job(job_id, token)
    except ResourceNotFound as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="job output is not complete")
    return job


def _job_file(services: Services, stored_path: str | None) -> Path:
    if not stored_path:
        raise HTTPException(status_code=404, detail="job output is unavailable")
    try:
        path = confined_path(services.settings.data_root, stored_path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="job output is unavailable") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="job output is unavailable")
    return path
