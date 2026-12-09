"""Health and local runtime diagnostics."""

from __future__ import annotations

import platform
from typing import Annotated, Any

import torch
from fastapi import APIRouter, Depends, Response

from satvision_ai.api.dependencies import Services, get_services

router = APIRouter(tags=["system"])


@router.get("/health")
def health(
    response: Response,
    services: Annotated[Services, Depends(get_services)],
) -> dict[str, Any]:
    if not services.worker.is_running:
        response.status_code = 503
    return {
        "status": "ok" if services.worker.is_running else "not_ready",
        "queue_depth": services.worker.queue_depth,
        "active_job": services.worker.active_job_id is not None,
    }


@router.get("/system")
def system_info() -> dict[str, Any]:
    cuda_available = False
    gpu_name = None
    total_memory = None
    try:
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            total_memory = int(torch.cuda.get_device_properties(0).total_memory)
    except RuntimeError:
        cuda_available = False
        gpu_name = None
        total_memory = None
    return {
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_bytes": total_memory,
        "device_default": "cuda" if cuda_available else "cpu",
    }
