# Task 003: Real PROBA-V dataset pipeline

## Source and integrity

The official ESA PROBA-V Super-Resolution archive is Zenodo record 6327426: `probav_data.zip`, 708,416,603 bytes, MD5 `7101101c7c91eeb5979d472861c1b784`. The downloaded archive is stored at `data/downloads/probav_data.zip` and extracted under `data/raw/probav/`. The downloader checks size and MD5 before the safe ZIP extraction step. Downloaded and extracted imagery is excluded from Git.

## Reproduction commands (Windows PowerShell)

Run all Python commands through the project environment:

```powershell
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $Python scripts\download_probav.py --download-dir data\downloads --extract-dir data\raw\probav
& $Python scripts\analyze_probav.py --data-root data\raw\probav --report-dir reports\generated
& $Python scripts\prepare_subset.py --data-root data\raw\probav --output-dir data\processed\probav_nir_12 --band NIR --scenes 12 --validation-fraction 0.25 --seed 42 --manifest-path data\manifests\probav_nir_12_manifest.json --eligibility-report reports\generated\probav_dataset_analysis.json
& $Python scripts\visualize_probav.py --data-root data\processed\probav_nir_12 --split validation --band NIR --output-dir reports\visualizations
& $Python -m pytest -q
```

The subset command uses the scene IDs marked eligible by the analysis JSON, samples without replacement using seed 42, and assigns whole scenes to train or validation. With 12 selected scenes and a 0.25 validation fraction, the split is 9 train and 3 validation. The manifest records scene IDs, split, source-relative paths, observation counts, and SHA-256 hashes of copied PNG files.

## Image values and display artifacts

Source imagery is copied byte-for-byte; no 8-bit conversion is used in the data subset. The analysis report records both source PNG bit depth/Pillow mode and decoded NumPy dtype. Per-role all-pixel and status-mask-clear intensity statistics are reported separately. Status map value 1 means clear; non-clear values are excluded from clear-only statistics, not replaced in the source imagery. Although the source documentation calls the imagery 14-bit, this scan observed valid-mask values above 16383. Those scenes remain eligible; the values are retained and reported without clipping. The baseline's explicit default data range is 65535, the uint16 code maximum, but its evaluation is not run as part of this task.

Visualization PNGs are display-only derivatives with labeled per-image percentile stretches; the LR panel is enlarged with nearest-neighbor solely for viewing. The HR panel is labeled reference imagery. Masks use green for clear pixels. The histogram uses original valid-pixel values on the uint16 range. These panels are not model outputs and make no claim of LR/HR co-registration.

## Real scan outputs

The measured archive inventory is written to:

- `reports/generated/probav_dataset_analysis.json` — full scene/file inventory, image encodings, pixel statistics, mask coverage, and issue details
- `reports/generated/probav_dataset_analysis.md` — summary tables and findings
- `reports/generated/probav_dataset_scenes.csv` — one row per scene
- `data/manifests/probav_nir_12_manifest.json` — deterministic 9/3 subset and file hashes
- `reports/visualizations/` — real NIR validation-scene display samples with per-image JSON metadata

## Measured results from the downloaded archive

Full scan completed on 2026-12-03. It found 1,450 scene directories, no missing band roots, and no missing, corrupted, or shape-invalid files. All training scenes passed the structural/mask eligibility checks: 566 NIR and 594 RED. Each training scene has one 384×384 HR reference, and each LR observation is 128×128.

| Partition | Scenes | LR observations | Mean LR observations / scene (min–max) | HR/status-mask clear coverage (mean, min–max) | Mean LR-mask clear coverage |
|---|---:|---:|---:|---:|---:|
| train/NIR | 566 | 10,905 | 19.27 (9–35) | 95.78% (75.13–100%) | 92.81% |
| train/RED | 594 | 11,389 | 19.17 (9–35) | 95.70% (75.13–100%) | 92.75% |
| test/NIR | 144 | 2,734 | 18.99 (10–30) | 95.26% (75.46–100%) | 93.51% |
| test/RED | 146 | 2,768 | 18.96 (10–30) | 95.95% (75.05–100%) | 93.47% |

Decoded science imagery is `uint16`, stored in 16-bit PNGs; status/quality masks decode as boolean from one-bit PNGs. Pooled across both bands and partitions, HR image pixels ranged 416–21,520; HR mask-clear pixels ranged 416–18,816 (mean 6,325.43, standard deviation 2,823.28). LR image pixels ranged 176–65,520; LR mask-clear pixels ranged 176–22,032 (mean 6,507.07, standard deviation 2,894.65). Mean mask coverage pooled across all scenes/observations was 95.71% for HR status maps and 93.11% for LR quality maps.

Mask-clear values exceeded the nominal 14-bit ceiling in 109 scenes (78 train/NIR, 30 test/NIR, 1 test/RED). The archive scan preserved and reported these values; it did not classify those scenes as corrupt or exclude them. No pixel conversion was applied to the subset.

The seed-42 NIR subset contains these 9 train scenes: `imgset0619`, `imgset0624`, `imgset0683`, `imgset0698`, `imgset0736`, `imgset0844`, `imgset0875`, `imgset1026`, `imgset1152`; and these 3 validation scenes: `imgset0626`, `imgset0708`, `imgset0822`. The split is disjoint. SHA-256 hashes for all 518 copied PNG files were compared with their raw source counterparts and matched.

No model was trained and the bicubic evaluation command was not run as part of Task 003.
