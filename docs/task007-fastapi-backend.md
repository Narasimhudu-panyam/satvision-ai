# Task 007: Production-oriented local FastAPI backend

## Scope and verified runtime

Task 007 wraps the Task 006D unified processor; it does not copy model classes or modify weights. The API accepts PNG, JPEG, TIFF and GeoTIFF uploads, inspects content and metadata, routes through `satvision_ai.unified_processing.process_image`, persists job state in SQLite, and serves the original-precision result separately from a display-only JPEG preview.

Verified environment on Windows:

| Component | Installed / observed |
|---|---:|
| Python | 3.11.18 (`.venv`) |
| FastAPI | 0.165.2 |
| Uvicorn | 0.56.0 |
| Pydantic | 2.14.4 |
| python-multipart | 0.0.34 |
| HTTPX (API tests) | 0.29.0 |
| Starlette / Pydantic Core | 1.10.0 / 2.50.5 |
| NumPy / Pillow / Rasterio | 2.4.6 / 13.0.0 / 1.4.4 |
| Bundled GDAL / PROJ | 3.10.3 / 9.6.0 |
| PyTorch / CUDA | 2.11.0+cu130 / available |
| GPU | NVIDIA GeForce RTX 2050, 4 GiB |

The five approved API/testing packages and their transitive requirements were installed from official PyPI binary wheels inside `.venv`. NumPy, Pillow, Rasterio, PyTorch and CUDA were preserved. `pip check` reports no broken requirements. The `api` and `api-test` optional dependency groups pin the direct packages in `pyproject.toml`; `requirements-api.lock` pins the resolved backend/test distribution set.

## Start locally

From the project root in PowerShell, without activating or changing a global Python installation:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: -e ".[dev,api,api-test,geo]" -c requirements-api.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn --app-dir src satvision_ai.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open Swagger UI at `http://127.0.0.1:8000/docs`, ReDoc at `/redoc`, and OpenAPI JSON at `/api/v1/openapi.json`. The host is loopback-only in the documented command. One Uvicorn worker is required: the API also holds an OS process lock for its data directory, preventing a second process from starting a separate inference queue against the same local GPU/database.

The API uses the existing PyTorch package; install the CUDA/CPU build that fits the machine separately before this optional dependency command. Rasterio is included here through the existing `geo` extra. The optional `.env.example` API values are templates; the project does not install a dotenv reader. Set overrides in the PowerShell process before starting Uvicorn, for example:

```powershell
$env:SATVISION_API_DATA_DIR = "data/api"
$env:SATVISION_API_MAX_UPLOAD_BYTES = "104857600"
$env:SATVISION_API_MAX_OUTPUT_BYTES = "1073741824"
$env:SATVISION_API_MAX_PIXELS = "40000000"
$env:SATVISION_API_MAX_BANDS = "32"
$env:SATVISION_API_MAX_OUTPUT_PIXELS = "80000000"
$env:SATVISION_API_QUEUE_SIZE = "8"
$env:SATVISION_API_TEMP_TTL_SECONDS = "86400"
$env:SATVISION_API_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
```

Defaults are a 100 MiB upload limit, 1 GiB output-file limit, 40 million input pixels, 32 bands, 80 million output pixels, eight waiting jobs and 24-hour cleanup for abandoned upload staging files. The engine does the deeper format, dimension and band validation. Database, uploads, outputs, previews, process lock, and generated benchmark reports are excluded from Git.

## API endpoints

| Method and path | Behavior |
|---|---|
| `GET /api/v1/health` | Liveness and queue state |
| `GET /api/v1/system` | Python, PyTorch, CUDA/GPU availability and VRAM; no local paths |
| `GET /api/v1/models` | Model availability, supported image categories/scales and limitations |
| `POST /api/v1/images/upload` | Content-sniffed upload; returns ID, inspection and one-time resource token |
| `GET /api/v1/images/{image_id}` | Authorized inspection metadata |
| `POST /api/v1/enhance` | Validate model route and queue a job; returns `202` and job ID |
| `GET /api/v1/jobs/{job_id}` | Authorized job state and sanitized result |
| `GET /api/v1/jobs/{job_id}/download` | Original-precision result file |
| `GET /api/v1/jobs/{job_id}/preview` | Separate browser-ready JPEG preview |
| `GET /api/v1/history` | Paginated history belonging to the supplied resource token |
| `DELETE /api/v1/jobs/{job_id}` | Delete a terminal authorized job and its output/preview files |

Uploads are verified from PNG/JPEG/TIFF signatures, then decoded by the existing inspection code. Client filenames are ignored and server-generated UUID names are used. The application checks the full request-body limit before multipart parsing, then checks the individual file limit and the existing engine pixel/band/output limits. A malformed or unsupported image receives `415`; incompatible model/scale selection receives `422`; queue saturation receives `503` with `Retry-After`.

Each upload returns a random capability token once. The server stores only its SHA-256 digest. Send it in `X-Resource-Token` for image and job operations; it never appears in a URL or response after upload. If a reference image is supplied, send its separate upload token in `X-Reference-Token` and set `confirm_reference_pairing=true`. The API verifies the reference belongs to that token and checks output dimensions and channel count before queueing. This explicit confirmation records the caller's assertion that it is a corresponding, aligned reference; the service cannot infer sensor pairing or geospatial registration from shape alone. Metrics are absent unless a reference is supplied and confirmed; no metrics are calculated for the Task 007 demonstration runs.

The local API has no user-account system. Resource tokens are capabilities for this single-user local service, not identity or tenant authentication. Do not bind this API to a public or shared network. Any remote or multi-user deployment needs real authentication/authorization, TLS and deployment hardening before the bind address is changed.

## Queue, persistence and output handling

The queue is bounded and has exactly one inference worker. Image inspection and model processing run outside the async event loop; the worker serializes CUDA work. Results reuse the `ProcessingResult` structure from Task 006D, with file paths removed from API responses. CUDA OOM retries and memory values come from that processor.

SQLite uses the built-in `sqlite3` module and WAL mode. Job states are `queued`, `processing`, `completed` and `failed`. On startup, jobs left queued/processing from a prior process are marked failed as interrupted; partial output/preview files are removed safely. On graceful shutdown the current job is allowed to finish and not-yet-started work is marked failed. The queue itself is intentionally in-memory, so interrupted jobs are not automatically retried. Upload files remain available for the local owner until manually removed; staging files abandoned by a crash are removed after the configured TTL.

The scientific output retains its original bit depth and GeoTIFF metadata as supported by Task 006D. A preview is a separate JPEG. Integer/float single-band previews use an 8-bit percentile display stretch; multi-band TIFF previews use the first three stored bands independently and are not asserted to be true-color composites. Neither preview operation changes the scientific result.

## Reproduce checks and local benchmark

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
git diff --check
```

For actual local samples, start the API as above and run:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_api.py --base-url http://127.0.0.1:8000
```

The verified run used the existing Oresund Sentinel-2 RGB JPEG, one PROBA-V training-scene NIR observation explicitly confirmed by the operator, and the Task 006D public-domain USGS 3DEP lidar DEM GeoTIFF. All three completed through real Uvicorn HTTP requests; Swagger UI and OpenAPI returned HTTP 200 with 10 path entries. The recorded run is in the ignored `reports/generated/task007_api_benchmark.json`.

| Input and route | Dimensions | Device / method | Engine time | API submit-to-complete | Peak PyTorch allocated / reserved |
|---|---:|---|---:|---:|---:|
| Sentinel-2 RGB, Real-ESRGAN x4 | 630x473 → 2520x1892 | CUDA / native AI x4 | 1.3354 s | 1.6392 s | 53,348,352 / 115,343,360 bytes |
| PROBA-V NIR `LR000.png`, RRDBNet x3 | 128x128 → 384x384 | CUDA / native AI x3 | 0.3058 s | 0.5800 s | 45,058,560 / 119,537,664 bytes |
| USGS 3DEP lidar DEM GeoTIFF, bicubic x2 | 1200x800 → 2400x1600 | CPU / interpolation | 1.9438 s | 2.4189 s | not applicable |

There were no OOM retries. Download and preview requests succeeded for all three. The downloaded RGB output was a 3-channel uint8 JPEG; the NIR output was a uint16 PNG. The GeoTIFF output was 1-band float32, EPSG:32612, nodata `-9999`, with its geographic extent preserved and 2 m source pixels becoming 1 m output pixels. Its real sample is lidar elevation data, not satellite imagery. The API metrics fields were `null` because the benchmark supplied no corresponding HR references. These timings are local demonstrations, not throughput guarantees or image-quality results. Learned RGB/NIR details are model estimates and are not asserted as verified geographic truth.

Final repository verification: **121 tests passed**; Ruff passed; `pip check` found no broken requirements; `compileall` passed; and `git diff --check` passed (Git printed only the existing Windows LF-to-CRLF notices). Checkpoint hashes were unchanged: pretrained RRDBNet `5b815ffe71ef50e9098b6191f3d886df783e2d0e07c033d9c2fb519a35d4634f`, ESRGAN-inspired model `8d18e79b8e104ecc7e6c2601dad9413965ace6ed03f9985cc0ee260df5f2cdbe`.

## Remaining limitations

- This is a single-user, local development service. It is not ready for public or multi-tenant deployment.
- The in-memory queue serializes one process and is deliberately not a distributed task broker.
- Uploaded source images do not yet have an API deletion endpoint; they remain in the ignored local data root until removed by the operator.
- Rasterio remains an optional project extra; the API reports a clear unsupported-backend error if it is absent.
- A supplied reference's shape and channel count can be validated, but sensor identity, temporal correspondence and geographic registration cannot be inferred safely.
- The benchmark is a service/inference demonstration only and does not establish model quality or scientific accuracy.
