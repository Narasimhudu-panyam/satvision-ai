# Task 007: FastAPI backend plan and dependency preflight

**Status:** Task 007 implementation completed after dependency approval; this file records the initial review and preflight.
**Reviewed:** 2026-12-09
**Branch:** `main`, at Task 006D commit `ec15d6cda5cf22ab79ef111c853c1e685158690d`.

## Repository and runtime review

The project uses a Python 3.11 `src/` package (`satvision_ai`) and has no existing API/backend package. The unified Task 006D engine already provides `inspect_image`, `ModelRegistry`, `route_model`, and `process_image`. Its `ProcessingResult` contains input/output dimensions, selected model, scale, whether AI-native scaling was used, processing method, duration, device, warnings, optional reference metrics, CUDA memory, and OOM retries. The backend should call this engine rather than duplicate model loading or image processing.

The image inspection layer handles PNG, JPEG, TIFF and GeoTIFF metadata and enforces defaults of 512 MiB input bytes, 40 million input pixels, and 32 bands. The engine also caps output at 80 million pixels by default. GeoTIFF support is optional through the already-installed Rasterio extra. Model weights and raw imagery are local-only and already excluded from Git.

Current local checks:

| Component | Observed |
|---|---|
| Python | 3.11.18, `.venv` |
| OS | Windows 10 (build 26300) |
| PyTorch | 2.11.0+cu130 |
| CUDA via PyTorch | Available |
| GPU | NVIDIA GeForce RTX 2050, 4 GiB |
| NumPy / Pillow / Rasterio | 2.4.6 / 13.0.0 / 1.4.4 |
| GDAL / PROJ | Rasterio-bundled 3.10.3 / 9.6.0 |
| Existing API packages | FastAPI, Uvicorn, Pydantic, python-multipart and HTTPX are absent |
| Existing environment consistency | `pip check`: no broken requirements |

The Task 006D commit is pushed and the worktree was clean before this planning document was added. No model weights, datasets, or generated output were staged or pushed.

## Dependency compatibility preflight

A no-install pip resolver dry run used the official PyPI index, Windows CPython 3.11 binary wheels only, and explicit constraints for the installed Torch, NumPy, Pillow and Rasterio versions. The proposed direct packages resolved without changing those installed versions:

| Role | Proposed version |
|---|---:|
| FastAPI | 0.165.2 |
| Uvicorn (minimal install) | 0.56.0 |
| Pydantic | 2.14.4 |
| python-multipart | 0.0.34 |
| HTTPX (API tests only) | 0.29.0 |

The resolver planned 15 new distributions total, including transitive packages: `annotated-doc 0.0.7`, `annotated-types 0.8.0`, `anyio 4.16.0`, `fastapi 0.165.2`, `h11 0.16.0`, `httpcore 1.0.9`, `httpx 0.29.0`, `idna 3.21`, `opentelemetry-api 1.46.1`, `pydantic 2.14.4`, `pydantic-core 2.50.5`, `python-multipart 0.0.34`, `starlette 1.10.0`, `typing-inspection 0.4.5`, and `uvicorn 0.56.0`. The Pydantic core CPython 3.11 Windows x64 wheel was available. Installed NumPy 2.4.6, Pillow 13.0.0, Rasterio 1.4.4 and PyTorch 2.11.0+cu130 all reported already satisfied.

This is a resolver compatibility result, not an installed/runtime integration test. The install remains approval-gated. Use plain `uvicorn` without the `standard` extra to avoid unrelated optional packages; use Python's built-in `sqlite3` rather than adding an ORM. FastAPI officially uses Starlette and Pydantic; its testing docs specify HTTPX for `TestClient`. PyPI metadata for the proposed packages lists Python 3.11 support. References: [FastAPI](https://pypi.org/project/fastapi/), [Uvicorn](https://pypi.org/project/uvicorn/), [Pydantic](https://pypi.org/project/pydantic/), [python-multipart](https://pypi.org/project/python-multipart/), [HTTPX](https://pypi.org/project/httpx/), and [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/).

### Approved installation outcome

The user approved the five direct packages above. They were installed into the existing `.venv` from official PyPI binary wheels; the resolved 15 distributions match the proposed set. Installed versions and CUDA were verified, `pip check` passed, and the existing Torch/CUDA/NumPy/Pillow/Rasterio versions were preserved. The completed implementation, live API benchmark, startup guide, tests and remaining limitations are documented in [the Task 007 technical report](task007-fastapi-backend.md).

## Proposed implementation shape

Add the API inside the existing package so it can import the engine directly:

```text
src/satvision_ai/api/
  __init__.py
  app.py                 # application factory and lifespan
  config.py              # validated environment-based local settings
  schemas.py             # request/response Pydantic models
  dependencies.py        # shared service access
  routes/
    health.py
    models.py
    images.py
    jobs.py
  services/
    uploads.py           # bounded copy, format validation, safe names
    processing.py        # Task 006D engine adapter and previews
    job_queue.py         # bounded queue, one inference worker
    job_store.py         # SQLite repository and recovery
```

Add API tests under `tests/api/` and operator documentation at `docs/task007-fastapi-backend.md`. Expose a Uvicorn import target such as `satvision_ai.api.app:app`; bind to `127.0.0.1` by default. Start with one Uvicorn process because the bounded queue and one-GPU-job limit are process-local.

## Endpoint and job design

Implement the requested `/api/v1` surface:

- `/health` reports service readiness without filesystem paths.
- `/system` reports Python/PyTorch/CUDA/device state without exposing local paths.
- `/models` lists model IDs, compatible categories/scales, availability, and limitations.
- `/images/upload` stores by server-generated ID, validates the actual decoded format, inspects image/spectral/geographic metadata, and returns a safe summary.
- `/images/{image_id}` returns inspection metadata for the uploaded resource.
- `/enhance` accepts an image ID plus model/scale/device options, validates routing compatibility, queues work, and returns `202` with a job ID.
- `/jobs/{job_id}` returns state and structured `ProcessingResult` fields.
- `/jobs/{job_id}/download` serves only that job's output; `/preview` serves a separate browser-oriented preview.
- `/history` returns bounded, paginated job summaries; `DELETE /jobs/{job_id}` removes only that authorized job and its owned files.

Use a bounded in-process queue and a single worker initially. The event loop must never run inference; processing will execute in a worker thread, with CUDA concurrency limited to one job. Persist queued/processing/completed/failed states in SQLite. On startup, mark jobs left in `processing` as interrupted and preserve their inputs; never report them as completed. Write outputs to a temporary job-owned path and atomically rename after successful processing. Keep structured errors safe for clients and detailed operational context out of public responses.

Use unguessable IDs and per-resource capability tokens (store only a token hash) for image/job status, history, preview, download and deletion; do not put tokens in URLs. This provides local resource ownership without adding a user-account system. Document that any public or multi-user deployment requires a real authentication/authorization layer and deployment security review.

## Security and scientific behavior

- Stream uploads to generated paths under a configured application data root; reject traversal, symlinks outside the root, collisions, malformed content, unsupported formats and oversized requests.
- Enforce configurable upload-byte limits before image processing, then retain the engine's pixel/band/output limits. Keep job queue length bounded and clean expired temporary files according to a configurable retention period.
- Default CORS to local development origins only; allow explicit configured origins and do not combine wildcard origins with credentials.
- Never return local paths or raw stack traces. Do not accept client filesystem paths.
- Reuse the existing router: RGB can use Real-ESRGAN or interpolation; verified NIR can use the NIR models; unknown grayscale defaults to interpolation; unsupported multispectral AI routes must fail or fall back only when explicitly requested.
- Scientific TIFF/GeoTIFF remains the output artifact. Any browser preview is a separate derived visualization and must be labeled as display-only; it cannot replace or alter the original bit depth, masks, or georeferencing.
- Compute PSNR/SSIM/MAE only when a caller supplied a valid corresponding reference and the existing engine verifies compatible shapes/masks. No reference means no metrics.

## Verification completed

1. API tests cover the main routes, upload sniffing/limits, bicubic jobs, GeoTIFF metadata, reference authorization/metrics gating, queue bound/single worker, capability access, and SQLite restart recovery.
2. The full existing and new suite passed (**121 tests**); Ruff, pip check, compilation, and `git diff --check` passed. Checkpoint hashes match the previous completion records.
3. Local Uvicorn HTTP requests exercised actual RGB, NIR and GeoTIFF samples and recorded runtime/memory results in the ignored benchmark JSON.
4. Existing checkpoint hashes were checked after backend work; runtime data and generated outputs remain ignored by Git.

No model was trained and no data was downloaded for Task 007. Existing local samples were used for the API integration benchmark.
