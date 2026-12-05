# SatVision AI

SatVision AI is a reproducible research foundation for satellite-image super-resolution. It includes verified PROBA-V dataset utilities, the Task 004 bicubic baseline, and a lightweight single-channel RRDBNet reconstruction generator with manifest-backed data loading and a masked-L1 training pipeline. It does not implement adversarial ESRGAN training.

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

The regular masked-L1 training loop supports small batches, gradient accumulation, CUDA mixed precision, deterministic seeds, optional validation-loss logging, checkpoint save/resume, and JSONL logs. The smoke option intentionally constructs only the manifest's training split. Normal training validation logging does not perform hyperparameter search or select checkpoints. Future learned-model evaluation uses `satvision_ai.model_evaluation.evaluate_model_scene`, which reuses Task 004's LR selection, mask and PSNR/SSIM/MAE functions without clipping predictions. No full training or adversarial training was started.

## Project map

- `src/satvision_ai/`: reusable data, interpolation, metrics, model, loss, and training functions
- `src/satvision_ai/models/`: RRDBNet generator modules
- `scripts/`: command-line entry points
- `tests/`: deterministic tests over synthetic arrays and temporary files only
- `configs/`, `docs/`: configuration examples and methodology notes
- `data/`: local data area; downloaded and prepared imagery is excluded from Git
- `reports/`: generated evaluation reports (not committed)

No model training or learned-model evaluation has been run. Task 003 dataset statistics and display-only visualizations and the Task 004 bicubic baseline are local evaluation artifacts, not learned-model results.

## Task 003: real dataset preparation

The official PROBA-V archive download, dataset analysis, deterministic 12-scene NIR subset, reproducible manifest, and display-only satellite visualization workflow are documented in [docs/task003-dataset-engineering.md](docs/task003-dataset-engineering.md). Raw imagery is excluded from Git. Task 003 does not run model training or bicubic evaluation.
