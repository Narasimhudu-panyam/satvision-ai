"""A bounded local queue with a single inference worker."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from satvision_ai.api.config import Settings
from satvision_ai.api.files import confined_path
from satvision_ai.api.previews import create_display_preview
from satvision_ai.api.store import JobStore
from satvision_ai.unified_processing import ModelRegistry, ProcessingResult, process_image

LOGGER = logging.getLogger(__name__)
Processor = Callable[..., ProcessingResult]


class JobWorker:
    """Runs inference outside the event loop and serializes all local GPU work."""

    def __init__(
        self,
        settings: Settings,
        store: JobStore,
        registry: ModelRegistry,
        processor: Processor = process_image,
    ) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.processor = processor
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=settings.queue_size)
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self.active_job_id: str | None = None

    @property
    def queue_depth(self) -> int:
        return self.queue.qsize()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done() and not self._stopping

    def start(self) -> None:
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="satvision-api-job-worker")

    def enqueue(self, job_id: str) -> None:
        self.queue.put_nowait(job_id)

    async def stop(self) -> None:
        """Finish the active job safely, then leave queued jobs marked interrupted."""
        self._stopping = True
        if self._task is not None:
            await self._task
            self._task = None
        self.store.mark_queued_interrupted()

    async def _run(self) -> None:
        while not self._stopping:
            try:
                job_id = await asyncio.wait_for(self.queue.get(), timeout=0.2)
            except TimeoutError:
                continue
            try:
                if self._stopping:
                    break
                self.active_job_id = job_id
                await self._process(job_id)
            finally:
                self.active_job_id = None
                self.queue.task_done()

    async def _process(self, job_id: str) -> None:
        self.store.update_job(job_id, "processing")
        job = self.store.get_job_internal(job_id)
        image = self.store.get_image(job["image_id"])
        input_path = confined_path(self.settings.data_root, image["file_path"])
        output_path = confined_path(self.settings.data_root, job["output_path"])
        preview_path = confined_path(self.settings.data_root, job["preview_path"])
        request = job["request"]
        reference_path: Path | None = None
        if request.get("reference_image_id"):
            reference = self.store.get_image(request["reference_image_id"])
            reference_path = confined_path(self.settings.data_root, reference["file_path"])

        try:
            result = await asyncio.to_thread(
                self.processor,
                input_path,
                output_path,
                scale=request["scale"],
                model=request["model"],
                confirm_nir=request["confirm_nir"],
                device=request["device"],
                registry=self.registry,
                reference_path=reference_path,
                max_file_bytes=self.settings.max_upload_bytes,
                max_pixels=self.settings.max_pixels,
                max_bands=self.settings.max_bands,
                max_output_pixels=self.settings.max_output_pixels,
            )
            public_result = result.to_dict()
            public_result.pop("input_path", None)
            public_result.pop("output_path", None)
            output_size_bytes = output_path.stat().st_size
            if output_size_bytes > self.settings.max_output_bytes:
                raise ValueError("configured output byte limit exceeded")
            public_result["output_size_bytes"] = output_size_bytes
            try:
                preview_notes = await asyncio.to_thread(
                    create_display_preview, output_path, preview_path
                )
                if preview_notes:
                    public_result["warnings"] = list(public_result.get("warnings") or []) + list(
                        preview_notes
                    )
            except Exception:
                LOGGER.exception("preview creation failed for job %s", job_id)
                public_result["warnings"] = list(public_result.get("warnings") or []) + [
                    "The scientific output completed, but a browser preview could not be created."
                ]
            self.store.update_job(job_id, "completed", result=public_result)
        except Exception as exc:
            LOGGER.exception("image processing failed for job %s (%s)", job_id, type(exc).__name__)
            output_path.unlink(missing_ok=True)
            preview_path.unlink(missing_ok=True)
            self.store.update_job(
                job_id,
                "failed",
                error="processing failed; check the input and selected model compatibility",
            )
