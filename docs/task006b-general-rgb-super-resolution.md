# Task 006B: General RGB Super-Resolution Integration

**Status:** Implemented and locally verified on 2026-12-06. This task adds a separate display-RGB inference path. It does not modify the PROBA-V NIR models or begin training.

## Research and model choice

Task 006A recommended keeping the PROBA-V NIR path intact and adding a separate RGB model/checkpoint namespace. It also cautioned that natural-image pretrained models are visual references until evaluated against sensor-matched satellite data. This implementation follows that boundary.

| Official model | Release weight size | Architecture / scale | Local decision |
|---|---:|---|---|
| `realesr-general-x4v3` | 4,885,111 bytes | Compact SRVGGNet, RGB, native x4 | Selected. Small release asset; exact official-compatible state dictionary loaded and used on the project RTX 2050. |
| `RealESRGAN_x4plus` | 67,040,989 bytes | RRDBNet, RGB, native x4 | Official asset: [`v0.1.0/RealESRGAN_x4plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth). Not downloaded or run. Its parameter/state-dict structure and upstream inference stack differ; it is a larger comparison model and not needed for this small integration. |

Both assets are listed by the [official Real-ESRGAN model zoo](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md); the selected model's architecture and x4 settings follow the [official inference implementation](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py). The selected file is downloaded from the [official v0.2.5.0 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0). The project repository is BSD-3-Clause licensed ([license text](https://github.com/xinntao/Real-ESRGAN/blob/v0.2.5.0/LICENSE)); this license notice is included under `licenses/`. The release does not provide a separate weight-license file. The model weights are kept outside Git; review upstream terms and training-data provenance before redistributing weights or using them in a commercial product.

The project's `.venv` already had Python 3.11.18 and PyTorch 2.11.0+cu130, with CUDA available on an NVIDIA GeForce RTX 2050 (4 GiB). No dependency was installed. An in-project SRVGGNet implementation loads the selected official checkpoint with strict key/shape checks and `torch.load(weights_only=True)`, avoiding BasicSR, Real-ESRGAN, OpenCV, and torchvision runtime dependencies. The selected x4v3 checkpoint's SHA-256 is `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`; expected size and digest are enforced by the downloader and loader. Python 3.11/PyTorch 2.11/CUDA compatibility was exercised end to end for x4v3 on this machine. x4plus was source/size checked only; its runtime compatibility was not tested here.

## Interface and compatibility limits

- RGB and NIR inference remain separate. Existing NIR model classes, checkpoints, reports, and data handling were not edited.
- The RGB interface accepts 8-bit PNG/JPEG RGB, palette, or RGBA input. PNG alpha is resized separately and retained for PNG output; ICC profile metadata is copied when present. Output is native x4 and refuses to overwrite an existing file.
- Grayscale, 16-bit PNG, TIFF/GeoTIFF, scientific reflectance/DN arrays, and multispectral inputs are rejected with explicit errors. No silent conversion to 8-bit RGB is performed. This pipeline does not preserve geospatial CRS/transform metadata and is not a scientific raster-processing interface.
- Overlapped tile inference uses a 34-pixel input halo (the model's 69-pixel receptive field) and writes only each tile's center region. Tile size is configurable. CUDA uses FP16; CPU fallback uses FP32. On CUDA OOM, tile size is reduced to 16 before retrying on CPU. The inference record reports the final device, retry count, elapsed time, and CUDA allocator peaks.
- Input/output values are display RGB values. Model output conversion to 8-bit is for image-file visualization only. It must not be applied to scientific imagery.

## Sample provenance and evaluation protocol

The only downloaded image is a 197,070-byte, 576x1024 RGB8 JPEG from NASA's [Landsat multimedia page](https://science.nasa.gov/mission/landsat/multimedia/). The page describes it as a Landsat 9 natural-color image of California poppies acquired 2023-04-15. Landsat-derived NASA/USGS imagery is public domain; the manifest retains `USGS/NASA Landsat` attribution. Its exact source URL, local SHA-256, decoded mode, dimensions, and limitations are in `data/manifests/task006b_landsat9_poppies.json`. This is a display-stretched JPEG, not raw or calibrated Landsat data; the file has no geospatial metadata.

No genuine same-sensor LR/HR reference was available for this sample. The evaluation therefore creates a **synthetic degradation experiment**: Pillow bicubic downsampling from 1024x576 to 256x144, then bicubic x4 and Real-ESRGAN native x4 reconstruction. Both predictions are compared with the source image using a fixed 8-bit data range of 255 and an all-valid mask. These scores describe this one synthetic visual experiment only; they are not evidence of real satellite super-resolution accuracy and do not justify using generated details as ground truth.

### Actual synthetic experiment results

| Method | PSNR (dB) | SSIM | MAE (8-bit) |
|---|---:|---:|---:|
| Bicubic x4 | 20.979962 | 0.458968 | 16.375882 |
| Real-ESRGAN general x4v3 | 20.394069 | 0.461807 | 17.497607 |
| Difference vs bicubic | -0.585893 | +0.002839 | +1.121724 |

The result is mixed: SSIM increased slightly, while PSNR and MAE regressed. There is no uniform improvement claim.

| Measurement | Observed value |
|---|---:|
| CUDA model inference | 0.315574 s |
| Model load | 0.051266 s |
| Bicubic resize | 0.009458 s |
| Tile / halo | 128 / 34 input pixels |
| OOM retries / CPU fallback | 0 / false |
| Peak CUDA allocated | 14,610,944 bytes |
| Peak CUDA reserved | 27,262,976 bytes |
| Device total memory reported | 4,294,443,008 bytes |

These are the observed run values, not a general throughput or memory guarantee. Startup, file decoding/encoding, and system-level memory outside PyTorch's allocator are not included in model inference timing or allocator peak.

Actual outputs were written under ignored generated-data paths:

- `reports/generated/task006b_rgb/task006b_rgb_synthetic_metrics.csv`
- `reports/generated/task006b_rgb/task006b_rgb_synthetic_metrics.json`
- `reports/generated/task006b_rgb/task006b_rgb_synthetic_metrics.md`
- `reports/generated/task006b_rgb/landsat9_poppies_synthetic_lr.png`
- `reports/generated/task006b_rgb/landsat9_poppies_bicubic_x4.png`
- `reports/generated/task006b_rgb/landsat9_poppies_realesrgan_x4.png`
- `reports/visualizations/task006b/landsat9_poppies_synthetic_x4.png`

The visualization labels the source reference, synthetic LR, bicubic output, Real-ESRGAN estimate, and error maps. “Reference” here means the original display JPEG used to synthesize LR; it is not a sensor-matched HR ground truth.

## Reproduction on Windows PowerShell

Run commands from the repository root. They use the project-local virtual environment and do not change global Python. No package installation is required for this integration.

```powershell
# Confirm the existing environment and CUDA device.
.\.venv\Scripts\python.exe scripts/check_environment.py

# Download only the 4.9 MB official model checkpoint (refuses overwrite;
# verifies expected byte count and SHA-256).
.\.venv\Scripts\python.exe scripts/download_realesrgan_rgb_weights.py

# Run one RGB PNG/JPEG through x4 tiled inference.
.\.venv\Scripts\python.exe scripts/infer_rgb.py `
  --input data/external/task006b/landsat9_poppies_rgb.jpg `
  --output reports/generated/task006b_rgb/landsat9_poppies_preview.png `
  --device cuda --tile-size 128 --tile-pad 34

# Reproduce the synthetic benchmark into its default report paths.
# The script refuses to overwrite existing outputs; choose a fresh output
# directory through its --help options if adapting this run.
.\.venv\Scripts\python.exe scripts/evaluate_rgb_sample.py `
  --device cuda --tile-size 128 --tile-pad 34

# Verify software and style after code changes.
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
git diff --check
```

Files for this task include the RGB module `src/satvision_ai/rgb_inference.py`, model architecture `src/satvision_ai/models/realesrgan_rgb.py`, RGB metrics `src/satvision_ai/rgb_metrics.py`, configuration `configs/realesrgan_rgb.json`, inference/download/evaluation scripts, and synthetic-only tests in `tests/test_realesrgan_rgb.py`. Raw imagery, weights, and generated reports remain excluded from Git.

## Limitations and next gate

This is a natural-image pretrained model applied to a single display-stretched satellite JPEG. There is no sensor-matched paired validation, geographic generalization test, reflectance fidelity assessment, registration assessment, or multispectral support. Tiled inference and CPU OOM fallback are implemented, but broad performance across huge imagery has not been benchmarked. Do not use the output for quantitative remote-sensing measurements. Task 006B ends here; Task 006C or any additional data/model work requires separate approval.
