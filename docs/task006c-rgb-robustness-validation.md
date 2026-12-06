# Task 006C: RGB Super-Resolution Robustness and Validation

**Status:** Complete. Evaluation ran locally on 2026-12-06 with the existing Python 3.11 environment and CUDA RTX 2050. No model was trained and no dependency was installed. Task 006B checkpoints and reports remain intact.

## Evaluation set and permitted use

This set contains three small RGB display images from two sensor families. The two new Sentinel-2 JPEGs total 615,657 bytes. Full Sentinel/Landsat products were not downloaded.

| Image | Display dimensions (W x H) | Provenance and license | Limitations |
|---|---:|---|---|
| Landsat 9 poppies | 576 x 1024 | [NASA Landsat multimedia](https://science.nasa.gov/mission/landsat/multimedia/); public domain as a Landsat-derived product; credit USGS/NASA Landsat. | Presentation-stretched JPEG, no map scale, CRS, or original reflectance. |
| Sentinel-2 Oresund Bridge | 630 x 473 | [Commons source page](https://commons.wikimedia.org/wiki/File:2019-01-02-00_00_2019-01-02-23_59_Sentinel-2_L2A_True_color_(53567395025).jpg), image by Sentinel Hub, CC BY 2.0. Credit “Sentinel Hub; Contains modified Copernicus Sentinel data 2019”; link the license and identify changes. | Rendered true-color JPEG; export GSD, CRS, transform, and nodata are unavailable. Sentinel-2 B02/B03/B04 are nominally 10 m in source products, but that is not established for this rendered file. |
| Sentinel-2 Algeria dunes | 2048 x 1664 | [Commons source page](https://commons.wikimedia.org/wiki/File:2023-01-03-00_00_2023-01-03-23_59_Sentinel-2_L2A_True_color_(53182869869).jpg), image by Sentinel Hub, CC BY 2.0. Credit “Sentinel Hub; Contains modified Copernicus Sentinel data 2023”; link the license and identify changes. | Flickr 2048-pixel rendition of a rendered RGB image; export GSD, CRS, transform, and nodata are unavailable. Sentinel-2 B02/B03/B04 are nominally 10 m in source products, but that is not established for this rendered file. |

CC BY 2.0 allows copying and adaptation with appropriate attribution, a license link, and notice of changes. Copernicus source attribution is also required; do not imply EU endorsement. See the [Copernicus Sentinel legal notice](https://cds.climate.copernicus.eu/licences/ec-sentinel). Full local paths, direct asset URLs, exact byte sizes, SHA-256 values, image dimensions, permitted-use notes, and preprocessing are recorded in `data/manifests/task006c_rgb_evaluation.json`.

## Protocol

The set has no genuine same-sensor LR/HR pairs. Every reported quality score is from an explicitly **synthetic degradation experiment**:

1. Decode RGB8 with Pillow and apply EXIF orientation.
2. Center-crop to dimensions divisible by four. Oresund changes from 630x473 to 628x472 (1 pixel removed from each horizontal side and 1 bottom row); the other images require no crop.
3. Downsample the cropped display image by exactly 4 with Pillow bicubic. Use that same image as the comparison reference.
4. Compare Pillow bicubic x4 and Real-ESRGAN native x4 at fixed `data_range=255`. Every cropped display pixel is treated valid. PSNR/MAE are pooled over RGB samples; SSIM uses the project's 7x7 valid-window definition and averages the three channel scores.

There is no sensor modulation-transfer function, blur/noise model, atmospheric effect, or registration estimate. Scores cannot be interpreted as sensor-matched reconstruction or scientific accuracy. A row-chunked SSIM option preserves the existing fixed 7x7 math while bounding temporary memory for larger images; default Task 006B calls retain their previous path.

## Actual synthetic metrics

| Sample | Method | PSNR (dB) | SSIM | MAE (8-bit) |
|---|---|---:|---:|---:|
| Landsat 9 | Bicubic | 20.979962 | 0.458968 | 16.375882 |
| Landsat 9 | Real-ESRGAN CUDA | 20.394069 | 0.461807 | 17.497607 |
| Sentinel-2 Oresund | Bicubic | 30.306170 | 0.779974 | 4.411032 |
| Sentinel-2 Oresund | Real-ESRGAN CUDA | 29.384950 | 0.757786 | 5.142698 |
| Sentinel-2 Oresund | Real-ESRGAN CPU | 29.385616 | 0.757843 | 5.140112 |
| Sentinel-2 Algeria | Bicubic | 31.660043 | 0.810147 | 3.626792 |
| Sentinel-2 Algeria | Real-ESRGAN CUDA | 30.910228 | 0.785999 | 4.305630 |

Weighted across 4,294,112 display pixels (12,882,336 RGB samples), bicubic scored **27.690544 dB / 0.760210 / 5.432097 MAE**; Real-ESRGAN CUDA scored **27.038823 dB / 0.739874 / 6.175415 MAE**. Relative to bicubic, pooled PSNR fell 0.651721 dB, SSIM fell 0.020335, and MAE rose 0.743318. Real-ESRGAN did not improve the aggregate metrics. Its small SSIM increase on the Landsat sample does not reverse the overall result.

The model adds edge and texture contrast in the bridge and terrain images. Some visual changes may be generated structure rather than recovered geography. These display samples cannot tell which details are true.

## Tiling, determinism, and performance

All primary CUDA predictions used tile size 128 and a 34-pixel input halo. The largest evaluation input was the 512x416 synthetic LR image derived from the 2048x1664 Sentinel-2 display JPEG; its x4 output was exactly 2048x1664 across the outer edges.

| Sample | CUDA inference | Tiles | Peak allocated / reserved |
|---|---:|---:|---:|
| Landsat, LR 144x256 | 0.216088 s | 4 | 14,610,944 / 27,262,976 bytes |
| Oresund, LR 157x118 | 1.067838 s | 2 | 12,124,160 / 27,262,976 bytes |
| Algeria, LR 512x416 | 1.627591 s | 16 | 22,426,624 / 29,360,128 bytes |
| Algeria, seam comparison tile size 256 | 0.291219 s | 4 | 46,090,752 / 65,011,712 bytes |

PyTorch reported 4,294,443,008 total CUDA memory bytes. There were no OOM retries or CPU fallbacks. CUDA timings include tiled inference but exclude model load and a 32x32 warm-up. The single CPU benchmark on Oresund took 0.725083 s. In this small case CPU was faster than the measured CUDA call; this is one local run, not a general performance claim. CPU and CUDA x4 results differed by 0.03455 DN mean and at most 1 DN.

On the large Algeria sample, predictions using 128- and 256-pixel input tiles differed by **0.007474 DN mean and 1 DN maximum**. The 4-output-pixel seam-band mean was 0.007389 DN, compared with 0.007459 DN in non-seam interior; outer-edge mean difference was 0.009460 DN. No larger seam error appeared in this comparison. Repeat inference on the Oresund sample was byte-identical on CPU and CUDA on this machine.

The actual file interface was also run with the pretrained model:

- JPEG input 630x473 produced 2520x1892 PNG output; model inference 0.852588 s.
- PNG input 157x118 produced 628x472 PNG output; model inference 0.317620 s.

The corresponding PNG outputs are `reports/generated/task006c_rgb/sentinel2_oresund_jpeg_file_inference.png` and `reports/generated/task006c_rgb/sentinel2_oresund_png_file_inference.png`; each has a `.png.json` metadata sidecar.

These are display RGB paths only. Tests reject 16-bit PNG, grayscale, TIFF/GeoTIFF, and six-channel arrays; there is no silent multispectral conversion.

## Generated artifacts

All sample files and generated artifacts remain excluded from Git. The reproducible metrics are in:

- `reports/generated/task006c_rgb/task006c_rgb_validation.csv`
- `reports/generated/task006c_rgb/task006c_rgb_validation.json`
- `reports/generated/task006c_rgb/task006c_rgb_validation.md`
- `reports/visualizations/task006c/landsat9_poppies_display_synthetic_comparison.png`
- `reports/visualizations/task006c/sentinel2_oresund_2019_synthetic_comparison.png`
- `reports/visualizations/task006c/sentinel2_sahara_2023_synthetic_comparison.png`
- `reports/visualizations/task006c/sentinel2_sahara_tile_agreement.png`

The figures label the original as a display-image reference, mark the LR creation as synthetic, and identify the model output as an estimate. The tile-agreement image displays the pixel difference between tile sizes with its maximum DN difference in the label.

## Recommendation

The general RGB model is operational for small 8-bit display images and this hardware. This evaluation does **not** justify RGB fine-tuning: the held-out references were generated from the same display images, not measured sensor pairs. Do not train based on these scores. A future training decision needs licensed sensor-matched imagery, acquisition-aware degradation, registration/validity metadata, and geographic train/validation/test separation. No training or Task 006D work was started.

## Reproduction

From the project root in PowerShell, using the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_task006c_rgb.py --tile-size 128 --tile-pad 34 --seam-tile-size 256
.\.venv\Scripts\python.exe scripts/infer_rgb.py --input data/external/task006c/sentinel2_oresund_2019-01-02.jpg --output reports/generated/task006c_rgb/reproduced_jpeg_x4.png --device cuda --tile-size 128 --tile-pad 34
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
git diff --check
```

To rebuild Markdown from an existing JSON/CSV run without repeating inference, use `--render-existing`. The evaluator refuses to overwrite existing artifacts.
