# Task 008: SatVision AI web application

**Status:** Implemented and verified locally on 2026-12-09. The application remains local-only; Task 009 was not started.

## Design and routes

The frontend follows the approved white, ocean-blue, and navy reference: a persistent eight-link header, Earth observation hero, capability strip, and three-column enhancement workspace with local system status on the left, image comparison in the center, and processing settings on the right. It has no dark theme. The eight routes are:

| Page | Route | Live data or behavior |
|---|---|---|
| Home | `/` | Interactive Earth, satellite orbit, capability summary, embedded processing workspace |
| Enhance | `/enhance` | Upload, inspect, compare, select compatible model/device/scale, process, download |
| Comparison | `/comparison` | Authorized source and processed display previews with an accessible divider, zoom, and fullscreen |
| Analysis | `/analysis` | Backend inspection and geographic metadata; metrics only when a corresponding reference was supplied |
| Models | `/models` | Backend model catalogue, availability, scale, and compatibility limits |
| History | `/history` | Jobs authorized by tokens held in the current tab; preview, download, and deletion |
| System | `/system` | Live backend, PyTorch/CUDA/GPU and queue facts; unavailable utilization is labeled as not reported |
| About | `/about` | Existing measured Task 006/006C evidence with the stated dataset limitations and acknowledgements |

The CSS uses responsive breakpoints for desktop, tablet, and phone layouts, touch/keyboard-operable comparison controls, collapsed mobile navigation, and `prefers-reduced-motion`. The Earth uses a locally stored NASA/GSFC Blue Marble texture documented in `frontend/public/assets/CREDITS.md`. The 3D component uses a low-power WebGL context, caps renderer pixel ratio at 1.35, pauses its rotation when dragged, and falls back to the texture image when reduced motion is requested or WebGL fails. No remote imagery or AI service is requested at runtime.

## Frontend and backend setup

Task 008 added the frontend inside `frontend/` and left Python dependency versions unchanged. The verified host versions were Node.js 24.18.0 and npm 11.16.0. Next.js 16.5.1 requires Node.js 20.9 or newer. Exact direct package versions are pinned in `frontend/package.json` and resolved in `frontend/package-lock.json`:

| Package | Version |
|---|---:|
| Next.js | 16.5.1 |
| React / React DOM | 19.3.1 |
| Tailwind CSS / `@tailwindcss/postcss` | 4.3.5 |
| Three.js / `@types/three` | 0.187.0 |
| React Three Fiber | 9.8.2 |
| Motion | 15.0.2 |
| Lucide React | 1.89.0 |
| TypeScript | 7.0.2 |
| Playwright test | 1.65.2 |

The dependency install and lockfile were generated from the official npm registry. `npm ls --depth=0` resolved the declared packages; no `--force` or legacy peer dependency override was used. The local Next config binds development and production servers to `127.0.0.1` and sets browser security headers. `.env.local.example` contains only the local API URL; `.env.local` is ignored by Git.

In PowerShell, start the already-installed local API and frontend in separate terminals from the project root:

```powershell
# Terminal 1: local API, one worker for the bounded processing queue
.\.venv\Scripts\python.exe -m uvicorn --app-dir src satvision_ai.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

```powershell
# Terminal 2: frontend
Push-Location frontend
node --version
npm --version
npm ci --registry=https://registry.npmjs.org
if (-not (Test-Path .env.local)) { Copy-Item .env.local.example .env.local }
npm run dev
Pop-Location
```

For a production-mode local run, use `npm run build` and then `npm start` inside `frontend/`. Both servers remain on loopback by default; do not expose this unauthenticated, single-user API publicly.

## API integration and scientific data handling

The frontend calls the Task 007 FastAPI service directly and reuses its model registry and processing engine. It requests `/api/v1/health`, `/system`, `/models`, image upload/inspection, `/enhance`, job status, previews, downloads, history, and deletion. The only backend addition for this task is the approved `GET /api/v1/images/{image_id}/preview` route. It requires `X-Resource-Token`, checks the uploaded resource, and serves an ephemeral JPEG made by the existing display-preview function; the preview file is cleaned up after the response. A masked integer raster preview is safely converted through float for display. Source-file bytes are not rewritten by preview generation.

The upload response returns a resource capability token. The browser keeps up to 20 resource entries per tab in `sessionStorage`, expires them after 12 hours, and places tokens in request headers; tokens are not added to URLs or committed. The token is a bearer capability scoped to its resource, not account authentication. Browser storage is accessible to same-origin JavaScript, so this local single-user app must not be treated as a multi-user security boundary.

Model choices and scales are filtered against the live backend catalogue and inspected input. A single channel is never classified as NIR by channel count: the user must confirm an untagged NIR source. That confirmation and reference-pair confirmation reset when the active image changes. Unsupported spectral data routes through safe interpolation. The browser displays only a derivative preview; the Download action fetches the backend result bytes, preserving the scientific output format. The end-to-end checks verified the RGB `.jpg`, NIR `.png`, and GeoTIFF `.tif` download names. The API backend's existing tests verify image format/geospatial handling; the frontend does not recalculate or invent scientific metrics.

## Real local integration run

Playwright used the production Next.js build in Microsoft Edge and the FastAPI server on loopback. It processed the following existing, local samples; Task 008 did not download a dataset:

| Input | Actual route | Observed result |
|---|---|---|
| `data/external/task006c/sentinel2_oresund_2019-01-02.jpg`, 630x473 rendered Sentinel-2 RGB | Real-ESRGAN RGB x4, CUDA | Completed in 4.30 s; 2520x1892 display comparison; downloaded JPEG |
| `data/processed/probav_nir_12/train/NIR/imgset0619/LR000.png`, 128x128 uint16 | User-confirmed RRDBNet NIR x3, CUDA | Completed in 0.85 s; 384x384 comparison; downloaded PNG |
| `data/external/task006d/meteor-crater-arizona-2m-lidar-dem-sample.tif`, 1200x800 float32, EPSG:32612 | Safe interpolation x2, CPU | Completed in 5.33 s; 2400x1600; input CRS/metadata shown; downloaded TIFF |

Times are the backend job durations returned to the real frontend during the final production-browser run. They depend on cache, host load, model loading, input, and selected device; they are not throughput guarantees. The GeoTIFF is a public-domain USGS 3DEP lidar-derived elevation raster, not satellite imagery. Provenance and license information for the RGB sample is recorded in `data/manifests/task006c_rgb_evaluation.json` and `docs/task006c-rgb-robustness-validation.md`; the elevation sample is documented in `data/manifests/task006d_geotiff_sample.json`.

No reference image was supplied for these jobs, so no PSNR, SSIM, or MAE was shown. The RGB source is rendered display imagery, not a calibrated sensor product. The NIR source is a training-partition scene and was used only to verify the UI/API route, not to make a validation claim. The GeoTIFF route demonstrated metadata display and safe interpolation, not geographic scientific accuracy. The source preview and model output preview are 8-bit display copies; the scientific download remains a separate backend file.

### Earth rendering sample

On the production build, a two-second `requestAnimationFrame` sample in headless Microsoft Edge measured 144.5 frames/s in the desktop 1365x768 viewport and 142.6 frames/s at a phone-emulated 390x844 viewport. The WebGL debug renderer reported **Intel UHD Graphics via ANGLE/D3D11**, not the RTX 2050. The phone viewport used browser device-scale-factor 3 while the canvas backing scale was capped at 1.35. These are browser/host measurements on this machine, not an RTX-specific benchmark or a real mobile-device result. On a mobile browser that cannot sustain WebGL, reduced-motion mode and the static texture fallback avoid requiring the 3D scene.

## Verification results

The final production Playwright run used desktop, tablet, and phone-sized Microsoft Edge projects: **4 passed, 8 skipped**. Viewport-specific checks run only in their designated project; mirrored checks are skipped to avoid repeating GPU inference. Coverage included all desktop routes and screenshots, RGB/NIR/GeoTIFF processing and format-appropriate downloads, NIR-confirmation reset after changing image, tablet workspace layout, and phone navigation/upload-preview behavior. Playwright produced the screenshots listed below.

Other verified commands/results:

- `npm run typecheck` — passed.
- `npm run build` — passed; all eight pages generated as static routes.
- `npm ls --depth=0` — passed with the pinned direct dependency set.
- `\.venv\Scripts\python.exe -m pytest -q` — **122 passed**.
- `\.venv\Scripts\ruff.exe check .` — passed.
- `\.venv\Scripts\python.exe -m pip check` — no broken requirements.
- `\.venv\Scripts\python.exe -m compileall -q src tests scripts` — passed.
- `git diff --check` — passed; Git only printed the existing Windows line-ending conversion notices.

Repeat frontend checks in PowerShell from `frontend/` with the backend running:

```powershell
npm run typecheck
npm run build
npm test
```

Repeat the Python regression checks from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
git diff --check
```

## Screenshots

The production screenshots are generated under `reports/generated/task008/screenshots/`, an ignored local-artifact directory so the screenshots, uploads, outputs, SQLite database, and model weights do not enter Git.

| Screenshot | Artifact |
|---|---|
| Homepage | `01-homepage.png` |
| Enhancement workspace with actual RGB result | `02-enhancement-workspace-rgb.png` |
| Before/after comparison | `03-before-after-comparison.png` |
| Analysis | `04-analysis.png` |
| Models | `05-models.png` |
| History | `06-history.png` |
| System | `07-system.png` |
| About | `08-about.png` |
| Mobile homepage | `09-mobile-homepage.png` |
| Mobile enhancement upload/preview | `10-mobile-enhancement.png` |
| Tablet enhancement workspace | `11-tablet-enhancement.png` |
| Confirmed NIR RRDBNet x3 workflow | `workflow-nir-rrdbnet.png` |
| GeoTIFF interpolation and metadata | `workflow-geotiff-bicubic.png` |

## Limitations and remaining work

- The FastAPI backend remains single-user and unauthenticated. Resource capability tokens restrict individual resources but do not provide accounts or authorization between users. Keep both services local until authentication, deployment security, retention, and rate/resource controls are designed.
- The API does not provide GPU utilization, host CPU utilization, or host RAM telemetry; the interface says so instead of estimating those values.
- Screenshot previews are display-only 8-bit derivatives. Users must download the backend's scientific output for precision, masks, and geospatial metadata.
- Real-ESRGAN is trained for general display imagery. Generated RGB texture is not validated sensor detail. Existing Task 006 NIR evaluation and Task 006C synthetic RGB results remain the only reported research evidence; this UI task created no model-quality measurements.
- The 3D rates were measured in browser emulation on the development host and do not establish performance on a physical phone or through a browser configured to use the RTX 2050.
- Screenshot artifacts are local and ignored by Git. The source assets and documentation are retained; uploaded examples, generated results, SQLite state, and model weights remain excluded.

Task 009 has not been started.
