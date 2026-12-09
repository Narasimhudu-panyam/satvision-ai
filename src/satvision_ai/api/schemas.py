"""Stable HTTP request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ImageUploadResponse(BaseModel):
    image_id: str
    access_token: str
    inspection: dict[str, Any]


class ImageInfoResponse(BaseModel):
    image_id: str
    inspection: dict[str, Any]
    uploaded_at: str
    file_size_bytes: int


class EnhanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_id: str = Field(min_length=36, max_length=36)
    reference_image_id: str | None = Field(default=None, min_length=36, max_length=36)
    confirm_reference_pairing: bool = False
    model: Literal[
        "auto", "bicubic", "interpolation", "realesrgan_rgb", "rrdbnet_nir", "esrgan_nir"
    ] = "auto"
    scale: Literal[2, 3, 4] = 4
    device: Literal["auto", "cpu", "cuda"] = "auto"
    confirm_nir: bool = False


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["queued"]
    queue_position: int


class JobResponse(BaseModel):
    job_id: str
    image_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    created_at: str
    updated_at: str
    request: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None


class HistoryResponse(BaseModel):
    items: list[JobResponse]
    limit: int
    offset: int
    total: int
