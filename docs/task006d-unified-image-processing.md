# Task 006D: Unified Satellite Image Processing Pipeline

## Scope and preservation

Task 006D adds a local library boundary for inspection, routing and inference in
`src/satvision_ai/image_inspection.py` and
`src/satvision_ai/unified_processing.py`. It does not change training loops,
model architectures, checkpoints, earlier evaluation reports, manifests or the
RGB-only inference API from Tasks 006B/006C. The model registry loads weights
lazily and verifies the existing completion markers and hashes before loading
the NIR generators. The Real-ESRGAN weight loader continues to verify the
existing pinned size and SHA-256.

This is a processing library and command-line wrapper, not a FastAPI server.
Its result dataclass is JSON serializable and reports input/output width and
height, selected model, factor, whether native AI scaling was used, method,
duration, device, CUDA allocator peaks, OOM retries, warnings, and optional
reference metrics.

## Inspection and classification

`inspect_image(path)` supports PNG, JPEG, TIFF and GeoTIFF. It reports file
format, decoded dimensions, channel count, dtype, bit depth per channel,
spectral names/tags, nodata values, valid-pixel coverage and geographic
metadata when Rasterio can read the file. PNG/JPEG do not require a geospatial
package. `read_image` returns HWC sample data and an HW validity mask without
converting uint16 sample values to uint8.

Single-band data is not automatically treated as NIR. The router requires an
explicit NIR label in file metadata or the caller's `confirm_nir=True` / CLI
`--confirm-nir`. RGB AI inference is limited to three-band uint8 RGB (an
8-bit PNG alpha channel is kept as a mask and preserved on output). The
existing NIR networks are limited to uint16 single-channel inputs and native
x3; this code uses the Task 005/006 reversible `DN / 65535` input convention
without clipping the input to a nominal 14-bit range.

## Routing table

| Input / choice | Selected operation | Scale constraints |
|---|---|---|
| Automatic verified RGB, uint8, 3 color bands (PNG may include alpha) | Existing Real-ESRGAN general-scene model when its local checkpoint is present | Native AI x4; otherwise bicubic, and x2/x3 always use bicubic |
| Automatic verified uint16 NIR | Existing pretrained RRDBNet when its completion marker and checkpoint are present | Native AI x3; other factors use bilinear interpolation |
| Explicit `esrgan_nir` | Existing adversarially trained NIR generator | Native AI x3, manual selection only; Task 006 validation showed PSNR and MAE regressions against bicubic |
| Unknown grayscale | Bicubic interpolation | x2/x3/x4; never inferred as NIR from one channel |
| Multispectral or other unsupported spectral data | Independent per-band bilinear interpolation | x2/x3/x4; no band mixing or spectral synthesis |
| Explicit `bicubic` / `interpolation` | Requested interpolation path | x2/x3/x4 |

The existing Real-ESRGAN x4 model and NIR x3 generators retain their native
AI scale. Other requested factors are resizing and are marked
`native_ai_scaling: false`. The RGB model was trained for general display
imagery, not validated satellite measurement enhancement. Its outputs can
contain plausible-looking geographic details that are not verified ground
truth. An unknown sensor or band never goes through an RGB model by channel
count alone.

## Tiling, validity and geospatial behavior

In-memory arrays are processed in overlapping tiles. Each tile includes a
halo (34 pixels for the RGB Real-ESRGAN receptive field, at least 2 for
interpolation); only the center core is copied into the output, preventing
internal tile-edge padding from becoming visible seams. The existing x4 RGB
path is isolated from the NIR path. Inference uses CUDA when requested and
available, retries with smaller tiles after a CUDA out-of-memory error, then
falls back to CPU. An explicit CUDA request fails clearly when CUDA is
unavailable. CUDA peak allocator bytes are returned when CUDA was used.

For masked interpolation, invalid source samples are excluded by normalized
bilinear resampling and the mask is projected with nearest-neighbor. Invalid
pixels are reset to the band's nodata value when present. Learned models fill
invalid input pixels with a valid-pixel median before inference, then project
the invalid mask back onto the output; they do not receive arbitrary nodata
sentinels as scene content. This is a practical mask treatment and does not
create new source observations.

TIFF/GeoTIFF uses a windowed read/compute/write loop with halo overlap. It
preserves CRS and geographic extent while multiplying pixel dimensions and
scaling the affine transform by `1 / scale`; this updates pixel resolution
without moving the represented bounds. Dataset tags, band descriptions,
band tags, units, scales, offsets, color interpretation, nodata and a
nearest-projected dataset validity mask are copied where supported by the
driver. For multi-band distinct masks or distinct per-band nodata values,
GeoTIFF's shared dataset mask/driver constraints apply; the output writes a
conservative shared mask and reports a warning for distinct nodata metadata.
PNG/JPEG inputs have no geospatial coordinates to preserve.

## Resource limits and output rules

Defaults are a 512 MiB input-file cap, 40 million source pixels, 32 bands and
80 million output pixels. They are configurable through the Python API; the
CLI exposes the tile/halo controls, while retaining the safe defaults. These
limits bound decompression and allocation exposure. TIFF/GeoTIFF is streamed
by windows; PNG/JPEG results are assembled in memory under the output-pixel
cap. Existing output paths are never overwritten. Scientific TIFF inputs
must be written to TIFF/GeoTIFF so bands, dtype and georeferencing are not
silently discarded. PNG output is limited to uint8 RGB or uint8/uint16
grayscale. JPEG output is limited to opaque uint8 RGB.

The current Pillow path explicitly rejects 16-bit RGB/RGBA and grayscale-alpha
PNG because it cannot guarantee lossless sample preservation for those
layouts. Use TIFF/GeoTIFF for multiband scientific samples. CMYK JPEG, BMP/GIF,
floating-point PNG output and more than 32 input bands are also unsupported;
each fails with an input/output validation error instead of being silently
reinterpreted.

## Optional Rasterio / GDAL backend

The project declares the optional `geo` extra as
`rasterio>=1.4.4,<1.5` in `pyproject.toml`; for a new Python 3.11 Windows
environment, install it in the local venv with:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[geo]"
```

The verified install used the official PyPI index and wheel-only selection:
`pip install --index-url https://pypi.org/simple --only-binary=:all:
rasterio==1.4.4`. The selected `rasterio-1.4.4-cp311-cp311-win_amd64.whl` was
25.7 MB. Dependency resolution kept NumPy 2.4.6 and did not propose changes to
PyTorch or Pillow. It installed Rasterio 1.4.4, affine 3.0.1, attrs 26.1.0,
certifi 2026.11.20, click 8.5.1, click-plugins 1.1.1.2, cligj 0.7.2 and
pyparsing 3.3.3. This is venv-local; no system GDAL or PATH changes were made.

Runtime reported Rasterio 1.4.4, bundled GDAL 3.10.3, and bundled PROJ 9.6.0.
The GTiff, PNG and JPEG GDAL drivers were present. The installed project
versions remain Python 3.11.18, NumPy 2.4.6, Pillow 13.0.0 and PyTorch
2.11.0+cu130; CUDA remained available. Rasterio's installation documentation
states that its PyPI wheels bundle GDAL-related libraries and that 1.4.4+
supports Python 3.10+ / GDAL 3.5+. It also cautions that PyPI wheels omit some
optional GDAL drivers, so availability of a non-core format driver must be
checked on the target file: [Rasterio installation guide](https://rasterio.readthedocs.io/en/stable/installation.html).

For projects that omit the extra, TIFF calls fail with an actionable
`RasterBackendUnavailable`; the RGB and PNG/JPEG paths remain independent of
Rasterio.

## CLI examples (PowerShell)

Use the existing environment; no install command is needed for PNG/JPEG:

```powershell
.\.venv\Scripts\python.exe scripts/process_image.py `
  --input data/external/task006c/sentinel2_oresund_2019-01-02.jpg `
  --output reports/visualizations/task006d/sentinel2_oresund_x4.png `
  --scale 4 `
  --model auto `
  --device auto `
  --tile-size 128 `
  --halo 34 `
  --result-json reports/generated/task006d/sentinel2_oresund_x4.json
```

For an explicitly verified but untagged PROBA-V NIR file, caller confirmation
is required:

```powershell
.\.venv\Scripts\python.exe scripts/process_image.py `
  --input data/processed/probav_nir_12/train/NIR/imgset0619/LR000.png `
  --output reports/visualizations/task006d/probav_imgset0619_rrdbnet_x3.png `
  --scale 3 `
  --model rrdbnet_nir `
  --confirm-nir `
  --device auto
```

No `--reference` means the engine calculates no PSNR, SSIM or MAE. With a
valid aligned reference, add `--reference <path>` and, for float rasters,
`--reference-data-range <positive value>`. The engine checks shape and band
count before reporting metrics; a reference alone does not establish
registration or sensor matching.

## Verification status

Automated tests use temporary synthetic arrays and georeferenced fixtures.
They verify format inspection, uint16 and float32 preservation, NIR/RGB/
multispectral routing, explicit confirmation, native-scale constraints,
nodata and masks, CRS and bounds, affine resolution changes, band count/order,
descriptions and tags, x2/x3/x4 interpolation, large-window seam equality,
reference-only metrics, safe failures and simulated CUDA OOM recovery. They
are software checks and are not satellite measurements.

### Real-image demonstrations

Both demonstrations used the existing local `.venv`, local checkpoints, and
CUDA on the NVIDIA GeForce RTX 2050 (4,294,443,008 bytes total VRAM). Neither
passed a reference image, so the result metrics are null and no image-quality
score is claimed.

| Source | Route and output | Time in `process_image` | Peak allocated / reserved CUDA memory | Notes |
|---|---|---:|---:|---|
| Task 006C Sentinel-2 Oresund display JPEG, 630x473 | Real-ESRGAN native x4, PNG 2520x1892 | 32.1050 s | 22,426,624 / 29,360,128 bytes | CUDA; zero OOM retries; display imagery only |
| PROBA-V train NIR `imgset0619/LR000.png`, 128x128 | verified Task 006 RRDBNet native x3, uint16 PNG 384x384 | 3.7457 s | 27,549,184 / 56,623,104 bytes | CUDA; zero OOM retries; training split input, no reference comparison |

The timing includes checkpoint verification/loading for these one-shot CLI
processes. The NIR output remained uint16; its observed output values were
2,968–9,334 DN in this run. Output files and exact structured summaries:

- RGB output: `reports/visualizations/task006d/sentinel2_oresund_realesrgan_x4.png`
- RGB result JSON: `reports/generated/task006d/sentinel2_oresund_realesrgan_x4.json`
- NIR output: `reports/visualizations/task006d/probav_imgset0619_LR000_rrdbnet_x3.png`
- NIR result JSON: `reports/generated/task006d/probav_imgset0619_LR000_rrdbnet_x3.json`

These artifacts are local and ignored by Git. The generated RGB pixels are
not verified map detail. The NIR run is an inference demonstration only; it
does not constitute validation and did not use its scene's HR reference.

### GeoTIFF runtime results

The downloaded real sample is a 1.69 MB public-domain USGS 3DEP Meteor Crater
2 m lidar DEM GeoTIFF. Its provenance, measured metadata and SHA-256 are in
`data/manifests/task006d_geotiff_sample.json`. It is a float32 elevation
surface derived from airborne lidar, **not satellite optical imagery**. The
source page describes the free 3DEP samples as public domain with USGS credit
([source and usage terms](https://xrtechgroup.com/satellite-image-gallery/free-dem-samples/)).
Inspection measured 1200x800 pixels, EPSG:32612, 2 m pixel size, nodata
`-9999`, 100% valid coverage, and elevation values from 1562.42297 m through
1750.31628 m. The latest engine run wrote an x2 output in 3.4037 s of processing time:
2400x1600 float32, EPSG:32612, same extent, 1 m pixel size, nodata and
coverage preserved. This demonstrates raster processing, not SR accuracy.
The latest local sample output is ignored by Git at
`reports/generated/task006d/meteor_crater_dem_bicubic_x2_verified.tif`; its
structured result is `reports/generated/task006d/meteor_crater_dem_bicubic_x2_verified.json`.

Synthetic georeferenced fixtures additionally processed uint8 grayscale at
x2/x3/x4, uint16 verified NIR at x3, RGB at x4, five-band uint16 at x2, and
float32 with nodata at x4. Checks confirmed unchanged CRS and bounds, the
affine transform scaled by `1/scale`, original band order/count/descriptions,
dtype, nodata and nearest-projected masks. RGB routes to Real-ESRGAN only for
three color bands with compatible uint8 data; five-band spectral data stayed
on independent bilinear interpolation even when learned models were available
in the test registry.

The repeatable larger-raster memory test is:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_geotiff.py `
  --width 3072 `
  --height 2048 `
  --tile-size 512 `
  --scale 2 `
  --halo 2
```

On this Windows host, the synthetic uint16 input held 6,291,456 pixels (12.0
MiB raw) and produced a 6144x4096 output (about 48.0 MiB of uint16 sample
values; 6,562,765 bytes as the compressed GeoTIFF). Windowed CPU processing
took 2.4321 s. Windows PSAPI measured a 612,417,536-byte total peak working
set; the peak increase above the pre-processing high-water mark was
59,572,224 bytes. This is one machine/run measurement and does not include a
claim that full output size is independent of scale or band count. The
benchmark creates and removes its synthetic input/output in a temporary
directory.

### Software checks and remaining blocker

Final verification: 109 tests passed; Ruff reported all checks passed;
`pip check` reported no broken requirements; `compileall` passed; and
`git diff --check` passed with only Windows LF-to-CRLF notices for README and
pyproject. The OOM was simulated in a test; no real inference run exhausted
VRAM. Synthetic fixtures and the large-raster benchmark are not satellite
evaluation results. The final environment is Python 3.11.18, NumPy 2.4.6,
Pillow 13.0.0, PyTorch 2.11.0+cu130 with CUDA available on an NVIDIA RTX
2050. Both the pretrained RRDBNet (`5b815ffe71ef50e9098b6191f3d886df783e2d0e07c033d9c2fb519a35d4634f`)
and completed GAN (`8d18e79b8e104ecc7e6c2601dad9413965ace6ed03f9985cc0ee260df5f2cdbe`)
checkpoint hashes still match their completion markers. No training or full
dataset download occurred.
