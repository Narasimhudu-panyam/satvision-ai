# SatVision AI

SatVision AI is a reproducible research foundation for satellite-image super-resolution. It includes verified PROBA-V dataset utilities, the Task 004 bicubic baseline, a lightweight single-channel RRDBNet reconstruction pipeline, and an ESRGAN-inspired adversarial training/evaluation path. Task 006 training is approval-gated and must not be confused with the earlier one-step engineering smoke test.

## Scientific scope

The ESA PROBA-V Super-Resolution dataset is a **multi-observation** task: each NIR scene contains one 384×384 high-resolution reference and several 128×128 low-resolution observations, with quality/status maps. The LR observations are not registered to one another, and reflectance scenes can change over their observation window. The initial baseline upsamples one selected LR observation with bicubic interpolation; it does not combine observations or claim to solve the full task. Pixel-wise metrics are only computed in the provided HR-clear pixels and where the selected LR quality mask maps to valid pixels. The report records the direct raster-grid comparison and its alignment limitation.

The supplied Zenodo URL `https://zenodo.org/records/10095086` is **not** the dataset: the record resolves to a beetle illustration. The official ESA Kelvins PROBA-V dataset is [Zenodo record 6327426](https://zenodo.org/records/6327426), archive `probav_data.zip` (708,416,603 bytes; MD5 `7101101c7c91eeb5979d472861c1b784`). Archive layout and task details are documented by the [ESA Kelvins data page](https://kelvins.esa.int/proba-v-super-resolution/data/). Dataset metadata was checked on 2026-11-23; the downloader validates the pinned archive checksum before extraction.

## Windows PowerShell setup (Python 3.11)

Install Python 3.11 and ensure `python` resolves to it. From the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python scripts/check_environment.py
python -m pytest
```

Install a PyTorch build appropriate for your machine separately if desired. The environment checker treats PyTorch and CUDA as optional and reports availability rather than assuming that CUDA works. An NVIDIA driver and `nvidia-smi` output do not by themselves prove CUDA is usable by PyTorch.

## Dataset workflow

The full archive is about 676 MiB compressed. Allow additional disk space for extraction. Download and safely extract the official archive:

```powershell
python scripts/download_probav.py --download-dir data/downloads --extract-dir data/raw/probav
```

The downloader resumes partial transfers when the server supports HTTP Range, verifies the MD5 from Zenodo metadata, and rejects unsafe archive paths. To use a mirror, pass `--url` and `--md5`; the expected checksum must be obtained from a trusted source. A checksum override is explicit and does not change the documented official checksum.

Inspect the NIR training scenes:

```powershell
python scripts/inspect_probav.py --data-root data/raw/probav --band NIR
```

Analyze both RED and NIR training/test partitions and write measured statistics, mask coverage, and missing/corrupt-file reports:

```powershell
python scripts/analyze_probav.py --data-root data/raw/probav --report-dir reports/generated
```

Prepare a deterministic, scene-level subset (default 20 scenes, 20% validation):

```powershell
python scripts/prepare_subset.py --data-root data/raw/probav --output-dir data/processed/probav_subset --band NIR --scenes 20 --validation-fraction 0.2 --seed 42
```

Run the analysis step first; preparation selects from its eligible-scene list and verifies the source archive checksum. The preparation step copies original PNG files without modifying them and writes a SHA-256 manifest. It never mixes observations from one scene across splits. Input is expected to follow the ESA archive layout `train/NIR/imgsetXXXX/{HR.png,SM.png,LRXXX.png,QMXXX.png}`. The official `test` partition has no HR reference and is therefore not used for evaluation.

## Bicubic baseline

Evaluate the validation split of the prepared subset:

```powershell
python scripts/evaluate_baseline.py --data-root data/processed/probav_subset --split validation --band NIR --report-dir reports/generated --data-range 65535
```

For each scene the baseline selects the LR observation with the greatest number of clear pixels, upsamples it to the HR dimensions using bicubic interpolation, and computes masked PSNR, SSIM and MAE. `data-range` is explicit; the current default is 65535 for the observed 16-bit PNG code range. Task 003 found valid-mask values above the nominal 14-bit ceiling in the archive, so the data is not clipped or rescaled. Reports are created only after actual images are read and evaluated. A perfect match has infinite PSNR, represented as JSON `null` with a note rather than a fabricated finite score. SSIM uses only 7×7 windows fully inside the valid mask.

The baseline operates on raster dimensions and does not estimate sub-pixel registration. PROBA-V observations may be spatially shifted; interpretation of pixel-wise metrics must account for that limitation. This single-observation baseline is an initial reference, not a multi-image solution.

## Task 004: real NIR bicubic validation baseline

Task 004 evaluated the three real PROBA-V NIR validation scenes from the Task 003 subset. The downloaded archive matched its pinned size (708,416,603 bytes) and MD5 (`7101101c7c91eeb5979d472861c1b784`); all 104 manifest-listed files for these scenes matched their SHA-256 values in both the raw tree and prepared subset. The results below are from real imagery, not synthetic tests.

| Scene | Selected LR | LR clear pixels | HR clear pixels | Joint valid coverage | PSNR (dB) | SSIM | MAE (DN) |
|---|---|---:|---:|---:|---:|---:|---:|
| imgset0626 | LR000.png | 99.3835% | 94.3359% | 94.1772% | 39.970679 | 0.954274 | 507.535431 |
| imgset0708 | LR006.png | 98.4558% | 88.4827% | 87.7563% | 42.059932 | 0.948514 | 388.889922 |
| imgset0822 | LR001.png | 100.0000% | 97.9309% | 97.9309% | 36.622636 | 0.960732 | 832.600505 |
| **Pooled aggregate** | — | — | — | **93.2882%** | **38.875649** | **0.954982** | **584.079692** |

Protocol: choose the LR frame with the most clear QM pixels, breaking ties by lexical filename; bicubic-upsample exactly 3x to 384x384; retain the decoded uint16 DN values and do not clip the prediction; compute metrics with a fixed `[0, 65535]` range. Valid pixels are the intersection of HR clear SM and the selected LR QM projected to the HR grid with nearest-neighbor sampling. SSIM uses 7x7 windows wholly inside that intersection. Pooled PSNR comes from pooled valid-pixel MSE; pooled MAE is pixel-count weighted and pooled SSIM is weighted by the count of valid windows. No parameters were selected using validation metrics.

The largest measured HR value among these scenes is 17,376 DN, above the nominal 14-bit ceiling. The fixed metric range is the full uint16 code range, not a validation-scene-derived range. Direct raster-grid comparisons were used without registration estimation or correction. The 3x nearest-neighbor mask projection is only a nominal mapping and does not establish geospatial registration; interpretation of these pixelwise metrics is limited accordingly. PROBA-V is a multi-observation SR dataset, while this is a single-observation bicubic baseline.

Run the same evaluation from Windows PowerShell in the project root with the existing environment:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_baseline.py `
  --data-root data/processed/probav_nir_12 `
  --split validation `
  --band NIR `
  --scene-ids imgset0626 imgset0708 imgset0822 `
  --report-dir reports/generated `
  --visualization-dir reports/visualizations `
  --data-range 65535
```

This writes per-scene rows and a pooled aggregate to `reports/generated/probav_nir_bicubic_validation.{csv,json,md}` and one labeled comparison PNG plus JSON sidecar per scene under `reports/visualizations/`. The figures show the real LR observation, bicubic prediction, HR reference, absolute error and quality masks. Their display stretches affect only visualization. The first measured run took 0.9251 s for metric computation, 1.3787 s for comparison rendering and 2.3400 s total on this environment; these timings are machine-dependent. Reports and figures are local generated artifacts and remain excluded from Git.

The comparison figures explicitly state that they are bicubic baseline visualizations, not AI-generated results. No ESRGAN/RRDBNet training or learned-model evaluation was performed for Task 004.

## Task 005: RRDBNet development and smoke verification

The implementation provides a Residual Dense Block, Residual-in-Residual Dense Block, and a single-channel RRDBNet with a configurable PixelShuffle scale. The initial configuration uses 32 feature channels, 16 growth channels, 3 RRDB blocks and 3x upsampling. Its parameter count is **642,337**. Input DN is scaled reversibly by `65535` without clipping; masked LR input values are filled with the patch-local median of clear LR pixels, while the supervised HR mask is `SM clear AND nearest-projected LR QM clear`. HR crops use the exact 3x LR crop coordinates. Registration is not estimated or corrected.

The CUDA smoke test used only training samples from `imgset1152` (`LR016.png` in the manifest's training split). It performed one FP16-autocast optimizer update on a 32x32 LR crop (96x96 HR target), with no validation loader. The masked normalized L1 was **0.425594** for that one batch; the pre-clipping gradient norm was **3.631130**, finite and nonzero across 100 parameter tensors. The checkpoint restored both model output (checked with `rtol=1e-6`, `atol=1e-7`) and optimizer state. This is a code-path smoke test, not evidence of learned image-quality improvement.

On the NVIDIA RTX 2050 (4 GiB, PyTorch 2.11.0+cu130), the verified run took **2.427 s** for the training loop and **4.867 s** from the training call through checkpoint restoration. Training peak memory was **15,250,432 bytes allocated** and **37,748,736 bytes reserved**; checkpoint-restoration peak was **15,654,912 allocated** and **37,748,736 reserved**. The device reports **4,294,443,008 total bytes**. Full-size `[1,1,128,128] -> [1,1,384,384]` finite forward passes also passed on CPU and CUDA. Verified smoke artifacts are local and ignored by Git: `checkpoints/task005_rrdbnet_smoke_verified.pt`, `reports/generated/task005_rrdbnet_smoke_verified.jsonl`, and `reports/generated/task005_rrdbnet_smoke_verified_summary.json`.

Run one new training-only GPU smoke test from PowerShell (choose output paths that do not already exist; the script refuses to overwrite them):

```powershell
.\.venv\Scripts\python.exe scripts/train_rrdbnet.py `
  --config configs/rrdbnet.json `
  --smoke-test `
  --device cuda `
  --checkpoint checkpoints/rrdbnet_smoke_repro.pt `
  --log reports/generated/rrdbnet_smoke_repro.jsonl `
  --summary reports/generated/rrdbnet_smoke_repro_summary.json
```

The regular masked-L1 training loop supports small batches, gradient accumulation, CUDA mixed precision, deterministic seeds, optional validation-loss logging, checkpoint save/resume, and JSONL logs. The smoke option intentionally constructs only the manifest's training split. Normal training validation logging does not perform hyperparameter search or select checkpoints. Learned-model evaluation uses the Task 004 LR selection, mask and PSNR/SSIM/MAE functions without clipping predictions.

## Task 006: ESRGAN-inspired training and evaluation

Task 006 provides RRDBNet masked-L1 pretraining, completed-run markers, a single-channel PatchGAN discriminator, masked relativistic-average losses, resumable GAN checkpoints, exact Task 004 model evaluation, comparison figures, and training-curve rendering. It does not use an RGB perceptual network on NIR data. All commands below use the existing `.venv`; they do not install packages.

An eight-update, training-only pilot is available for throughput and memory estimates. It uses only the 9 manifest training scenes and does **not** create a complete-pretraining marker or provide a quality evaluation. The full Phase 1 run below has now completed from seed 42 initialization, with no pilot checkpoint used.

```powershell
.\.venv\Scripts\python.exe scripts/train_rrdbnet.py `
  --config configs/task006_pretraining.json `
  --pilot-steps 8 `
  --device cuda
```

For a new run, use the configured 100-epoch masked-L1 pretraining command:

```powershell
.\.venv\Scripts\python.exe scripts/train_rrdbnet.py `
  --config configs/task006_pretraining.json `
  --device cuda
```

The Task 006 pretraining config is separate from the Task 005 config, preserving the earlier default paths. It logs every epoch and saves resumable named snapshots every 10 epochs, alongside a latest-checkpoint copy. If interrupted, resume from the latest checkpoint using the same config and device:

```powershell
.\.venv\Scripts\python.exe scripts/train_rrdbnet.py `
  --config configs/task006_pretraining.json `
  --device cuda `
  --resume checkpoints/task006_rrdbnet_pretrained.pt
```

Completion is certified only after all configured epochs finish and the marker SHA-256 matches the checkpoint. Validation scenes are not loaded during pretraining by default.

### Verified Phase 1 run

The completed CUDA run used all 9 training scenes, 32x32 LR crops, batch size 1, four-step gradient accumulation, mixed precision, and 100 epochs. It completed 4,997 optimizer updates with final normalized training masked-L1 **0.0124991**. Three isolated FP16 gradient overflows were skipped by GradScaler at epochs 41, 53, and 93; each reduced the scale and training continued without consecutive instability. Cumulative per-epoch training time was **1,486.31 seconds (24m 46s)**. PyTorch allocator peak was **25,677,312 bytes allocated / 48,234,496 bytes reserved** (about 24.5/46.0 MiB; this does not include all driver or desktop VRAM use). The final model and optimizer states restored successfully from epoch 100.

The SHA-256 verified checkpoint is `checkpoints/task006_rrdbnet_pretrained.pt`; ten-epoch snapshots are retained beside it. The epoch JSONL log is `reports/generated/task006_rrdbnet_pretraining.jsonl`, and its 100-record curve is `reports/visualizations/task006_rrdbnet_pretraining_curve.png`.

The completed model was evaluated on the three held-out Task 004 scenes using the identical selected LR frames, masks, nominal-grid alignment, fixed data range 65535, and pooled masked PSNR/SSIM/MAE protocol. Bicubic was reproduced exactly. Results:

| Model | Pooled PSNR (dB) | Pooled SSIM | Pooled MAE (DN) |
|---|---:|---:|---:|
| Bicubic | 38.875649 | 0.954982 | 584.079692 |
| RRDBNet pretrained | 39.515650 | 0.950118 | 539.631394 |

RRDBNet improved pooled PSNR by 0.640002 dB and reduced MAE by 44.448298 DN, while pooled SSIM decreased by 0.004865. Scene-level results are mixed; see `reports/generated/task006_model_comparison.md` and the comparison figures in `reports/visualizations/task006/`. At this Phase 1 checkpoint, adversarial training had not yet run. The estimates remain subject to nominal registration limitations and are not independently verified ground truth.

### Completed Phase 2 adversarial training and Phase 3 evaluation

The approved 50-epoch CUDA run started from the SHA-256 verified Phase 1 checkpoint and used only the nine manifest training scenes. It completed 2,496 optimizer updates after four isolated AMP overflow skips. Training-function duration was **1,678.06 seconds**; peak PyTorch allocator usage was **35,342,336 bytes allocated / 58,720,256 bytes reserved**. Resumable checkpoints were saved every five epochs, and the final generator, discriminator and optimizer states restored successfully.

The final model was evaluated with the same selected LR frames, valid masks, nominal 3x raster alignment, metric range 65535, and pooled masked metrics used in Task 004. Validation data was not used for tuning.

| Model | Pooled PSNR (dB) | Pooled SSIM | Pooled MAE (DN) |
|---|---:|---:|---:|
| Bicubic | 38.875649 | 0.954982 | 584.079692 |
| RRDBNet pretrained | 39.515650 | 0.950118 | 539.631394 |
| ESRGAN-inspired | 38.723054 | 0.955832 | 608.145985 |

ESRGAN-inspired output improved pooled SSIM but regressed pooled PSNR and MAE versus both bicubic and pretrained RRDBNet. Per-scene results, overflow events, training curves, checkpoint verification, and scientific limitations are in `reports/generated/task006_phase2/task006_final_report.md`; actual comparison figures are in `reports/visualizations/task006_phase2/`.

Before any prolonged adversarial run, execute the bounded eight-update GPU pilot. It writes separate pilot-only artifacts, estimates the configured 50-epoch runtime, verifies checkpoint restoration, and does not create an adversarial completion marker:

```powershell
.\.venv\Scripts\python.exe scripts/train_esrgan.py `
  --config configs/esrgan.json `
  --base-config configs/rrdbnet.json `
  --device cuda `
  --pilot-steps 8 `
  --checkpoint checkpoints/task006_esrgan_pilot.pt `
  --log reports/generated/task006_esrgan_pilot.jsonl
```

Review the measured losses, GPU memory, stability, and projected runtime, then obtain explicit approval before running:

```powershell
.\.venv\Scripts\python.exe scripts/train_esrgan.py `
  --config configs/esrgan.json `
  --base-config configs/rrdbnet.json `
  --device cuda
```

The GAN command verifies the pretraining completion marker and checkpoint hash, loads only train-split patches, clips generator and discriminator gradients, detects non-finite values, and saves optimizer/scaler/RNG state every five epochs. Quality masks are propagated through the discriminator's exact receptive field; invalid input areas receive the same median fill in real and generated discriminator inputs. Patches without a fully valid discriminator receptive field contribute masked L1 only and are counted in the log. AMP overflow skips are logged with scaler changes; three consecutive skipped updates stop the run. The configured adversarial coefficient is a research starting value, not a validation-tuned choice.

Resume an interrupted GAN run from its last completed epoch with the same settings:

```powershell
.\.venv\Scripts\python.exe scripts/train_esrgan.py `
  --config configs/esrgan.json `
  --base-config configs/rrdbnet.json `
  --device cuda `
  --resume checkpoints/task006_esrgan_latest.pt
```

For a Phase 1-only comparison, evaluate the fixed Task 004 validation scenes against bicubic and pretrained RRDBNet:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_task006.py `
  --device cuda
.\.venv\Scripts\python.exe scripts/plot_training_curves.py `
  --log reports/generated/task006_rrdbnet_pretraining.jsonl
```

To include the completed adversarial model in a three-model comparison, pass its completion marker:

```powershell
.\.venv\Scripts\python.exe scripts/plot_training_curves.py `
  --log reports/generated/task006_esrgan_training.jsonl
.\.venv\Scripts\python.exe scripts/evaluate_task006.py `
  --device cuda `
  --gan-marker checkpoints/task006_esrgan.complete.json
```

Evaluation checks that the same three LR frames and valid-pixel counts as Task 004 are used; the metric range is fixed at 65535. Metrics are pooled with Task 004's pixel/window weighting. Learned predictions are never clipped; finite predictions outside `[0,65535]` remain in the error calculations. Figures label HR as source reference and learned outputs as generated estimates whose details are not scientifically verified. Nominal grid matching is not proof of registration.

For the completed three-model Phase 3 comparison, pass `--gan-marker checkpoints/task006_esrgan.complete.json` to `scripts/evaluate_task006.py`; this was run into the separate `reports/generated/task006_phase2/` and `reports/visualizations/task006_phase2/` paths to preserve the earlier Phase 1 reports. The discriminator uses 63x63 receptive fields. If masks leave no fully valid field in a 32x32 LR crop, GAN losses are skipped for that patch; an epoch with no valid discriminator update fails clearly. Review training-only logs before proposing future settings changes, and never tune them on the three validation scenes.

## Project map

- `src/satvision_ai/`: reusable data, interpolation, metrics, model, loss, and training functions
- `src/satvision_ai/models/`: RRDBNet generator modules
- `src/satvision_ai/gan_training.py`: masked ESRGAN-inspired training loop and checkpoint verification
- `scripts/`: command-line entry points
- `tests/`: deterministic tests over synthetic arrays and temporary files only
- `configs/`, `docs/`: configuration examples and methodology notes
- `data/`: local data area; downloaded and prepared imagery is excluded from Git
- `reports/`: generated evaluation reports (not committed)

Task 006 Phase 1 pretraining, Phase 2 adversarial training, and Phase 3 evaluation are complete as reported above. Task 005's one-step smoke artifacts remain implementation checks only. Task 003 dataset statistics, Task 004 bicubic results, and Task 006 model comparisons are real-data artifacts; the synthetic test suite is software verification only.

## Task 006B: separate RGB visual inference

An optional, separate 8-bit RGB path integrates the official Real-ESRGAN `realesr-general-x4v3` checkpoint for PNG/JPEG x4 tiled inference. It keeps the existing one-channel PROBA-V NIR pipeline and checkpoints separate, uses the existing project `.venv` without new packages, supports CPU fallback, and rejects scientific/multispectral or >8-bit input instead of silently converting it. Model output is a display estimate, not measured satellite detail.

The completed synthetic experiment uses a public-domain Landsat 9 display JPEG, synthetically downsamples it, then compares bicubic and Real-ESRGAN outputs against the original display image. On this single synthetic sample, bicubic measured 20.979962 dB PSNR / 0.458968 SSIM / 16.375882 8-bit MAE; Real-ESRGAN measured 20.394069 / 0.461807 / 17.497607. This is mixed performance, not sensor-paired satellite validation. RTX 2050 inference took 0.315574 s with 14,610,944 bytes peak PyTorch CUDA allocation at tile 128 and halo 34. See [the Task 006B report](docs/task006b-general-rgb-super-resolution.md) for provenance, license/source links, exact results, limitations, and PowerShell reproduction commands. The image, downloaded checkpoint, and generated reports are excluded from Git.

## Task 006C: RGB robustness checks

Task 006C evaluates the same model against synthetic x4 degradations of three legally documented RGB display images: one Landsat 9 and two Sentinel-2. With the fixed 255 data range, weighted bicubic metrics were 27.690544 dB PSNR / 0.760210 SSIM / 5.432097 MAE; Real-ESRGAN measured 27.038823 / 0.739874 / 6.175415. The model regressed on the aggregate synthetic metrics. Tile-size comparison on the 2048x1664 sample differed by 0.007474 DN mean and 1 DN maximum. These visual JPEGs are not sensor-matched references or calibrated reflectance, so the results do not justify fine-tuning or scientific claims. See [the Task 006C report](docs/task006c-rgb-robustness-validation.md) and [sample manifest](data/manifests/task006c_rgb_evaluation.json). Raw sample images and generated report outputs remain excluded from Git.

## Task 003: real dataset preparation

The official PROBA-V archive download, dataset analysis, deterministic 12-scene NIR subset, reproducible manifest, and display-only satellite visualization workflow are documented in [docs/task003-dataset-engineering.md](docs/task003-dataset-engineering.md). Raw imagery is excluded from Git. Task 003 does not run model training or bicubic evaluation.

## Task 006D: unified local image processing

The unified library layer inspects PNG/JPEG/TIFF properties, routes compatible 8-bit RGB to the separate Real-ESRGAN x4 display model, routes verified one-band uint16 NIR to the existing x3 RRDBNet, and uses bicubic or per-band bilinear interpolation for other categories. A one-channel image is never inferred to be NIR from its shape: provide explicit spectral metadata or `--confirm-nir`. Learned outputs are estimates, and the ESRGAN-inspired NIR generator remains a manual choice because its Task 006 metrics regressed against bicubic in PSNR and MAE.

Run a local image operation from PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/process_image.py `
  --input data/external/task006c/sentinel2_oresund_2019-01-02.jpg `
  --output reports/visualizations/task006d/sentinel2_oresund_x4.png `
  --scale 4 `
  --model auto `
  --device auto `
  --result-json reports/generated/task006d/sentinel2_oresund_x4.json
```

Use `--model interpolation` or `--model bicubic` to select resizing explicitly. Real-ESRGAN is native x4; existing NIR generators are native x3. Other factors use interpolation. Use `--confirm-nir` only when the source is known to be NIR; then `--model rrdbnet_nir --scale 3` can select the trained NIR model. Pass `--reference` and, for floating rasters, `--reference-data-range` to enable metrics. No reference means no PSNR/SSIM/MAE are computed.

PNG/JPEG processing needs only the existing Pillow/PyTorch environment. GeoTIFF uses the optional `geo` extra (`rasterio>=1.4.4,<1.5` for the Python 3.11 project environment). Rasterio 1.4.4 with bundled GDAL 3.10.3 and PROJ 9.6.0 was installed from the official PyPI CPython 3.11 Windows x64 wheel into `.venv`; no global GDAL or PATH changes were made. Synthetic fixtures and a small public-domain USGS 3DEP lidar DEM confirmed GeoTIFF read/write, grid transforms, masks, data types and band metadata. The measured DEM sample and its provenance are recorded in [the Task 006D sample manifest](data/manifests/task006d_geotiff_sample.json). The engine caps input file size, dimensions, band count, and output pixel count. GeoTIFF output writes overlapping windows, preserves CRS, scaled affine transform, band descriptions/tags, nodata and projected validity masks. Display RGB files have no invented CRS. See [Task 006D implementation notes](docs/task006d-unified-image-processing.md) for routing, mask semantics, limits, benchmark results, and remaining limitations.

Real inference demonstrations used the existing CUDA environment: the Task 006C Oresund RGB JPEG ran through native x4 Real-ESRGAN in 32.1050 s (22,426,624 bytes peak allocated), and a PROBA-V training NIR frame ran through native x3 RRDBNet in 3.7457 s (27,549,184 bytes peak allocated). Both produced actual files under the ignored `reports/visualizations/task006d/`; neither used an HR reference or generated metrics. The uint16 NIR output remained 16-bit. No checkpoint was modified.

GeoTIFF verification used Rasterio 1.4.4 / bundled GDAL 3.10.3 / PROJ 9.6.0. A public-domain USGS 3DEP lidar DEM (1200x800 float32, EPSG:32612, 2 m pixels, nodata -9999) was processed to 2400x1600 in 3.4037 s; CRS, extent, nodata and float32 values were retained and pixel size became 1 m. Synthetic georeferenced tests covered uint8 grayscale x2/x3/x4, uint16 NIR x3, RGB x4, five-band uint16 x2, and float32 x4. A 3072x2048 synthetic uint16 raster was tiled to x2 in 2.4321 s with a measured 59,572,224-byte working-set increase over its pre-processing high-water mark. The real lidar DEM is a geospatial I/O demonstration, not a satellite SR quality sample; see [provenance manifest](data/manifests/task006d_geotiff_sample.json).

Final Task 006D checks: **109 tests passed**, Ruff passed, `pip check` found no broken requirements, compilation passed and `git diff --check` passed (with Windows LF-to-CRLF notices only). The existing RRDBNet and GAN checkpoint hashes still match their completion markers. No training or large dataset download was performed.

## Task 007: local FastAPI backend

The API reuses the Task 006D image inspection, routing, GeoTIFF and model-processing code. It adds versioned upload, image inspection, model/system information, bounded asynchronous jobs, SQLite history, downloads and separate display-only previews. Uploads are content-sniffed and resource-token protected. Only one API process and one inference worker may use a data directory at a time.

Install the pinned API/test dependencies in the existing local environment and start the loopback-only server from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: -e ".[dev,api,api-test,geo]" -c requirements-api.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn --app-dir src satvision_ai.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Swagger UI is at `http://127.0.0.1:8000/docs`. The service defaults to local storage under ignored `data/api/`; `SATVISION_API_*` settings are listed in `.env.example` and [the Task 007 backend guide](docs/task007-fastapi-backend.md). The example file is a template; set overrides in the PowerShell environment before server startup. Do not bind this unauthenticated, single-user service to a public interface; resource tokens do not replace multi-user authentication.

An actual local Uvicorn run exercised the existing Sentinel-2 RGB image through Real-ESRGAN x4 in 1.3354 s, a PROBA-V NIR LR frame through RRDBNet x3 in 0.3058 s, and a public-domain USGS 3DEP lidar GeoTIFF through bicubic x2 in 1.9438 s. All three upload, job, download and preview flows completed; Swagger and OpenAPI returned HTTP 200. Downloaded outputs were verified as uint8 RGB JPEG, uint16 NIR PNG, and float32 GeoTIFF with CRS, bounds, nodata and scaled resolution retained. No HR references were supplied, so these are integration timings only and contain no quality metrics. The GeoTIFF sample is lidar elevation data rather than satellite imagery. Full per-sample details and memory values are in [the Task 007 technical report](docs/task007-fastapi-backend.md).

Task 007 verification: **121 tests passed**; Ruff, `pip check`, compilation and `git diff --check` passed. The existing RRDBNet and ESRGAN-inspired checkpoint SHA-256 values remained unchanged.

## Task 008: local web application

The Next.js frontend lives in `frontend/` and follows the approved white, ocean-blue, and navy SatVision design. Its eight routes are Home, Enhance, Comparison, Analysis, Models, History, System, and About. The Home page includes an interactive Earth scene, an orbiting satellite, and the processing workspace. Earth uses a locally stored, credited NASA Blue Marble texture, a low-power WebGL context, a device-pixel-ratio cap of 1.35, and a static texture fallback for reduced motion or unavailable WebGL.

Run the backend in one PowerShell terminal and the frontend in another. Both bind to loopback:

```powershell
# Terminal 1, from the project root
.\.venv\Scripts\python.exe -m uvicorn --app-dir src satvision_ai.api.app:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2
Push-Location frontend
node --version  # Node 20.9 or newer; verified here with v24.18.0
npm --version   # verified here with 11.16.0
npm ci --registry=https://registry.npmjs.org
if (-not (Test-Path .env.local)) { Copy-Item .env.local.example .env.local }
npm run dev
Pop-Location
```

`frontend/package-lock.json` pins the frontend dependency graph. The install used the official npm registry without force peer-dependency flags. Direct versions include Next.js 16.5.1, React 19.3.1, Tailwind CSS 4.3.5, Three.js 0.187.0, React Three Fiber 9.8.2, Motion 15.0.2, Lucide React 1.89.0, TypeScript 7.0.2, and Playwright 1.65.2. `npm ls --depth=0`, TypeScript, and the optimized production build passed.

The browser calls the existing `/api/v1` FastAPI endpoints for health, system/model capabilities, uploads, inspection, enhancement jobs, polling, previews, downloads, history, and deletion. The approved `GET /api/v1/images/{image_id}/preview` route requires the upload capability token and returns an 8-bit display derivative; the scientific source remains unchanged. Upload-issued capability tokens are held in tab-scoped `sessionStorage` for up to 12 hours and are sent in headers, never URLs. This remains a local, single-user service: do not expose it publicly without real user authentication and deployment hardening. Browser previews are display-only; use Download for the original-precision result. Metrics are shown only when the caller supplies and confirms a corresponding reference.

The production browser tests used the local Sentinel-2 Oresund JPEG, a prepared PROBA-V NIR LR image with explicit NIR confirmation, and the documented USGS 3DEP GeoTIFF. All three jobs completed through the UI. Browser downloads returned `.jpg`, `.png`, and `.tif`; the NIR workflow used CUDA RRDBNet x3 and GeoTIFF used CPU interpolation x2 with CRS and metadata displayed. No reference was supplied, so the UI returned no quality metrics. In the latest recorded production-browser run, backend job durations were 4.30 s for RGB Real-ESRGAN x4, 0.85 s for NIR RRDBNet x3, and 5.33 s for 1200x800 float32 GeoTIFF x2 interpolation. These are individual machine- and cache-dependent observations, not performance guarantees. The GeoTIFF is elevation data, not satellite imagery.

Re-run the frontend checks from PowerShell:

```powershell
Push-Location frontend
npm run typecheck
npm run build
npm test
Pop-Location

# From the project root, with the local .venv
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
git diff --check
```

Verified Task 008 results: **4 Playwright checks passed and 8 viewport-specific checks were skipped** across desktop, tablet, and phone-sized Edge projects; **122 Python tests passed**; frontend typecheck/build, Ruff, `pip check`, Python compilation, and `git diff --check` passed. Screenshots for all eight routes and actual RGB, NIR, GeoTIFF, tablet, and mobile workflows are in ignored local artifacts under `reports/generated/task008/screenshots/`. Full evidence, API scope, timings, browser rendering measurements, and limitations are in [the Task 008 implementation report](docs/task008-frontend-development.md).
