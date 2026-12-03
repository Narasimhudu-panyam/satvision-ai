# SatVision AI

SatVision AI is a reproducible research foundation for satellite-image super-resolution. Phase 1 provides an environment diagnostic, verified PROBA-V dataset utilities, a single-image bicubic baseline, masked evaluation metrics, and synthetic unit tests. It does not train or implement ESRGAN.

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

## Project map

- `src/satvision_ai/`: reusable data, interpolation, metrics, and report functions
- `scripts/`: command-line entry points
- `tests/`: deterministic tests over synthetic arrays and temporary files only
- `configs/`, `docs/`: configuration examples and methodology notes
- `data/`: local data area; downloaded and prepared imagery is excluded from Git
- `reports/`: generated evaluation reports (not committed)

No model training or super-resolution evaluation has been run. Task 003 dataset statistics and display-only visualizations are local analysis artifacts, not model results.

## Task 003: real dataset preparation

The official PROBA-V archive download, dataset analysis, deterministic 12-scene NIR subset, reproducible manifest, and display-only satellite visualization workflow are documented in [docs/task003-dataset-engineering.md](docs/task003-dataset-engineering.md). Raw imagery is excluded from Git. Task 003 does not run model training or bicubic evaluation.
