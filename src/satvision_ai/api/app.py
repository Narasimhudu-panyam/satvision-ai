"""FastAPI application factory for local SatVision AI processing."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from satvision_ai.api.config import Settings
from satvision_ai.api.dependencies import Services
from satvision_ai.api.files import confined_path, remove_stale_staging
from satvision_ai.api.middleware import RequestBodyLimitMiddleware
from satvision_ai.api.process_lock import SingleProcessLock
from satvision_ai.api.routes.health import router as health_router
from satvision_ai.api.routes.images import router as images_router
from satvision_ai.api.routes.jobs import router as jobs_router
from satvision_ai.api.routes.models import router as models_router
from satvision_ai.api.store import JobStore
from satvision_ai.api.worker import JobWorker, Processor
from satvision_ai.unified_processing import ModelRegistry, process_image

LOGGER = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    processor: Processor = process_image,
) -> FastAPI:
    """Build an app; tests may supply an isolated data root and processor."""
    runtime_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        for directory in (
            runtime_settings.data_root,
            runtime_settings.upload_root,
            runtime_settings.staging_root,
            runtime_settings.output_root,
            runtime_settings.preview_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        process_lock = SingleProcessLock(runtime_settings.data_root / "api-process.lock")
        process_lock.acquire()
        worker: JobWorker | None = None
        try:
            store = JobStore(runtime_settings.database_path)
            store.initialize()
            interrupted_paths = store.unfinished_paths()
            recovered = store.recover_unfinished()
            for stored_path in interrupted_paths:
                try:
                    confined_path(runtime_settings.data_root, stored_path).unlink(missing_ok=True)
                except (OSError, ValueError):
                    LOGGER.warning("could not clean an interrupted job output")
            removed_staging = remove_stale_staging(
                runtime_settings.staging_root,
                runtime_settings.temp_ttl_seconds,
            )
            if recovered or removed_staging:
                LOGGER.info(
                    "API startup recovery: interrupted_jobs=%d stale_staging_files=%d",
                    recovered,
                    removed_staging,
                )
            registry = ModelRegistry(project_root=runtime_settings.project_root)
            worker = JobWorker(runtime_settings, store, registry, processor=processor)
            application.state.services = Services(runtime_settings, store, worker, registry)
            worker.start()
            yield
        finally:
            try:
                if worker is not None:
                    await worker.stop()
            finally:
                process_lock.release()

    application = FastAPI(
        title="SatVision AI API",
        description=(
            "Local-only satellite image processing API. Learned outputs are model estimates; "
            "scientific validity depends on sensor-specific validation."
        ),
        version="1.0.0",
        openapi_url="/api/v1/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(runtime_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Resource-Token", "X-Reference-Token"],
        expose_headers=["Content-Disposition", "X-Satvision-Preview"],
    )
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=runtime_settings.max_request_bytes,
    )
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(models_router, prefix="/api/v1")
    application.include_router(images_router, prefix="/api/v1")
    application.include_router(jobs_router, prefix="/api/v1")
    return application


app = create_app()
