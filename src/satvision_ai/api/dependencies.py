"""FastAPI dependencies shared across route modules."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Request

from satvision_ai.api.config import Settings
from satvision_ai.api.store import JobStore
from satvision_ai.api.worker import JobWorker
from satvision_ai.unified_processing import ModelRegistry


@dataclass
class Services:
    settings: Settings
    store: JobStore
    worker: JobWorker
    registry: ModelRegistry


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_resource_token(request: Request) -> str:
    token = request.headers.get("X-Resource-Token")
    if not token or len(token) > 256:
        raise HTTPException(status_code=401, detail="X-Resource-Token is required")
    return token
