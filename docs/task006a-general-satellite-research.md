# Task 006A: General Satellite Dataset Research and Preparation Plan

**Research date:** 2026-12-06

**Scope:** Read-only repository review and public-source research. No packages were installed, datasets or model weights were downloaded, or models trained for this task. Dataset volumes below are source-reported archive sizes; local free space was checked for planning only.

## Recommendation

Keep the completed PROBA-V NIR pipeline, checkpoints, metrics, and tests unchanged. Add a separate, band-aware ingestion and inference path, followed by a separate RGB model configuration and checkpoint. Do not turn the current NIR checkpoint into a general-purpose model or represent generated texture as measured ground truth.

For a later paired multispectral prototype, **SEN2VENµS version 2** is the best technical fit among the reviewed datasets: it pairs Sentinel-2 surface reflectance at 10 m/20 m with same-day, spatially registered VENµS references at 5 m, provides eight supervised bands, includes georeferenced GeoTIFF patches, and has per-site archives. Its current full archive is 139.5 GB and the VENµS reference bands are CC BY-NC 4.0, so it is unsuitable for a full local download now and may be unsuitable for commercial use. The smallest listed site archive is FGMANAUS (121.2 MB in the current Zenodo record); its low pair count and limited geography make it a smoke-test candidate only, not a generalization benchmark. Inspect its current pair count and data before choosing it.

For RGB domain imagery, SpaceNet provides high-resolution RGB imagery and mapping labels, but not matched LR/HR super-resolution pairs. WorldStrat provides a direct multi-frame Sentinel-2-to-SPOT pairing, but the high-resolution Airbus imagery is non-commercially licensed and the complete Zenodo record is 107 GB. These two datasets serve different purposes and should not be treated as interchangeable SR ground truth.

Use a **small RGB RRDBNet configuration** as the first project-native RGB model after the data path exists. Compare training from scratch against a separately checkpointed transfer-learning run. Treat Real-ESRGAN and SwinIR pretrained weights as optional external RGB visual baselines until they have been tested against sensor-matched references. Start with masked pixel reconstruction loss and sensor-aware degradation; defer adversarial loss until the paired-data protocol and fidelity checks are stable.

## Existing repository and compatibility boundary

The repository was reviewed at the `main` branch before edits. Existing code has distinct data, model, training, evaluation, and visualization modules. The current behavior is deliberately NIR-specific in several places:

- `src/satvision_ai/torch_data.py` implements `ProbaVNIRPatchDataset`, loads the NIR manifest, expects uint16 PROBA-V PNGs and maps LR crops to HR crops on the nominal 3x grid.
- `src/satvision_ai/normalization.py` scales nonnegative PROBA-V DN values by 65535 and rejects values outside that dataset-specific range.
- `src/satvision_ai/models/discriminator.py` rejects any input channel count other than one.
- `src/satvision_ai/models/rrdbnet.py` has configurable input/output channels and integer PixelShuffle scale, but its project default, checkpoint, evaluation protocol, and documentation are the one-channel 3x PROBA-V configuration.
- `configs/rrdbnet.json` and `configs/esrgan.json` point to the existing NIR data and checkpoints. Existing reports document completed Task 004–006 experiments.

Implementation should add new generalized raster/data interfaces and a new RGB config/checkpoint namespace. Any refactor of existing shared components needs regression tests proving the NIR pipeline and saved checkpoints still work. Keep model weights and raw datasets out of Git as existing ignore rules require.

## Dataset comparison

| Dataset/source | Resolution, channels, and data | Genuine SR supervision | Scale and alignment caveats | Size and license | Fit for this project |
|---|---|---|---|---|---|
| **PROBA-V (existing)** | Existing project subset is single-channel NIR with uint16 LR/HR imagery and quality masks. The official challenge is multi-observation SR. | Yes: LR observations and HR reference are part of the dataset. | Existing Task 004 evaluates one selected observation against the reference on the nominal 3x grid; it does not establish exact geospatial co-registration. | Already present in the project data area; the dataset archive is not part of Git. | Preserve as the NIR regression path and benchmark. It does not supply RGB supervision. |
| **Sentinel-2 MSI** | 13 bands: four at 10 m, six at 20 m, three at 60 m. Level-2A includes surface reflectance. | Ordinary Sentinel-2 products are not same-band LR/HR pairs. Bands at different native resolutions are not interchangeable HR targets. | Resampled products may put bands on a common grid without creating additional measured spatial detail. Different bands also have different spectral responses. | Copernicus Sentinel access is free, full, and open subject to its legal notice and attribution rules. A complete product can be large; size varies by tile/product and should be inventoried before download. | Good source for scalable multispectral inputs and operational inference tests. Not the first paired SISR target without a separate reference sensor/dataset. |
| **Landsat 8/9 OLI/TIRS** | OLI reflective bands are 30 m; panchromatic is 15 m; TIRS is natively 100 m (some products resample it). Collection 2 Level-1 uses uint16 DN with metadata scaling. | No general same-band LR/HR pair. The 15 m panchromatic band is not a spectrally equivalent 15 m reference for each 30 m multispectral band. Cross-sensor Sentinel-2 targets need temporal, spectral, and registration controls. | Panchromatic sharpening is a distinct fusion problem; it must not be scored as if PAN were each band’s same-band truth. | USGS states Landsat products have no use restrictions and are public domain; cite the collection and retain scene metadata. | Excellent accessible multispectral/temporal source and future cross-sensor work, but not a simple paired SISR dataset. |
| **SpaceNet** | High-resolution satellite data, primarily RGB for many challenges; some releases include multispectral, SAR, or temporal imagery. The catalog spans approximately 67,000 km² with over 11 million building footprints and about 20,000 km of road labels. GSD and sensors vary by challenge. | No general matched LR/HR SR pairs. Labels are mapping annotations, not HR image references. | Off-nadir, temporal, sensor, and geographic variation can matter. A selected challenge’s imagery and terms must be checked separately. | SpaceNet says license varies by dataset; some releases use CC BY-SA 4.0. Download footprints and archive size vary; do not assume the full catalog fits locally. | Strong source for RGB satellite domain adaptation, segmentation-context checks, and geographic diversity. Not a supervised SR ground-truth source by itself. |
| **WorldStrat** | Nearly 10,000 km²; Airbus SPOT 6/7 HR imagery about 1.5 m/pixel paired with multiple Sentinel-2 LR revisits at 10 m/pixel. Processed HR is 12-bit radiometry; full record includes L1C/L2A variants and metadata/splits. | Yes: multi-frame LR acquisitions with a high-resolution reference image. This is a cross-sensor, multi-frame setting, not a guaranteed simultaneous same-sensor pair. | Revisit timing and sensor response differ. Validate per-scene registration and use only the declared train/validation/test split or a stricter geographic holdout. | Zenodo currently lists **107.0 GB** total. Airbus HR is **CC BY-NC 4.0**; Sentinel-2 and labels are CC BY 4.0; source code is BSD-3-Clause. | Best-reviewed RGB-oriented true multi-frame SR source if non-commercial terms are acceptable and storage is available. Full download does not fit the currently free D: space. |
| **SEN2VENµS v2** | 29 sites and 132,955 256×256 HR patches are described in the dataset paper. Sentinel-2 10 m/20 m surface reflectance is paired with VENµS 5 m reference data for eight bands; v2 includes 20 m Sentinel-2 B11/B12 but explicitly has no higher-resolution VENµS reference for SWIR. GeoTIFF patches are stored as signed 16-bit integers and divided by 10,000 to recover surface reflectance. | Yes: same-day, spatially registered VENµS references, acquired within 30 minutes at most. This is sensor-paired supervision, not a perfect noise-free same-sensor observation. | The paper documents differing spectral response and possible parallax from VENµS viewing angles; at least half of selected sites have VENµS zenith angles above 25°. Respect masks and inspect alignment residuals. Do not count B11/B12 as paired HR targets. | Current v2 Zenodo files total **139.5 GB**; per-site archives allow subset selection (smallest listed: FGMANAUS, 121.2 MB). Sentinel-2 Theia files use Etalab Open Licence 2.0; VENµS HR reference files use **CC BY-NC 4.0**; remaining files use CC BY 4.0. | Best technical multispectral paired-data pilot. The complete archive does not fit on D: and its HR license is non-commercial. Begin only after approval and license review. |

### Dataset choice and scope

1. Preserve PROBA-V as the single-band NIR regression baseline.
2. For supervised multispectral research, evaluate a small SEN2VENµS v2 site archive first, then add a geographically independent site only after confirming the license, pair count, masks, affine/CRS, and alignment. Keep the held-out site completely out of training and tuning.
3. For RGB-domain breadth, use SpaceNet imagery as RGB-only/domain data, with an explicitly synthetic LR degradation experiment if needed. Do not claim it supplies real paired HR truth.
4. Consider WorldStrat for multi-frame RGB SR only when non-commercial use is acceptable and storage is expanded. The full 107 GB record is already larger than free local space before extraction.
5. Sentinel-2 and Landsat scenes can exercise raster ingestion and inference, but resampling bands or scenes onto a shared grid does not turn them into true SR pairs.

## Pretrained RGB model comparison

| Model family | What is available | Strengths | Risks and recommendation |
|---|---|---|---|
| **RRDBNet / ESRGAN family** | RRDBNet is an architecture family, not a single pretrained model. The project has a small 32-feature, 16-growth, 3-RRDB NIR generator. Common ESRGAN/Real-ESRGAN weights use materially different capacity, scales, and upsampling blocks. | Convolutional and comparatively straightforward to tile; the current implementation already exposes configurable input/output channels and scale. A separate RGB instance can share the tested architecture while keeping its own weights. | Do not load the NIR weights into the RGB model or assume third-party state dictionaries are shape-compatible. Adapt only with explicit key/shape mapping and a restore test. Recommended project-native RGB starting architecture. |
| **Real-ESRGAN** | Official repository provides pretrained general-image models such as RealESRGAN_x4plus and tiled inference options. Its method trains on synthetic high-order degradation, including blur, resize, noise, and compression. | Convenient RGB visual inference baseline; tile option supports larger images. | Natural-image RGB weights and degradations are not calibrated for satellite sensors, scientific reflectance, or multispectral values. The paper reports line distortion and GAN artifacts. Use as a clearly labeled visual reference only until sensor-matched evaluation. Check source-code and weight terms individually before redistribution or product use. |
| **SwinIR** | Official SwinIR repository has classical/lightweight and real-world SR variants; its reported SR training data are natural-image datasets such as DIV2K/Flickr2K. Code is Apache-2.0 (with dependencies subject to their own terms). | Strong non-GAN architecture to compare; available RGB and grayscale restoration experiments. | Transformer windows and larger model variants add implementation and memory complexity on a 4 GiB card. Natural-image pretraining still has domain and radiometry mismatch. Use a lightweight variant as a later independent baseline, with tiled/window-aligned inference and full protocol checks. |

### Training strategy

- **Train from scratch:** Recommended first scientific baseline for a sensor-matched paired subset. It avoids importing natural-image color/radiometry assumptions and makes the loss, normalization, and degradation protocol explicit. Limited sites can overfit; hold out whole geographic sites and report that limitation.
- **Transfer learning:** A useful controlled experiment after the scratch baseline. Start from a compatible RGB checkpoint only after verifying architecture, scale, training data, license, and channel conventions. Fine-tune on train sites only; keep an independent scratch/transfer comparison. Reinitialize mismatched first/last layers rather than silently coercing them.
- **Pretrained integration:** Keep Real-ESRGAN and SwinIR as separate inference adapters/checkpoint namespaces. Do not describe their output as sensor-calibrated or scientifically verified. Evaluate on real paired, held-out reference data before using quantitative claims.

The first RGB experiment should use masked L1 or Charbonnier reconstruction loss, per-band metrics, and a physically justified sensor/degradation model. A GAN/perceptual objective is a later optional experiment; RGB VGG features or natural-image perceptual losses are not automatically valid for NIR/SWIR or reflectance. No validation score should select weights, normalization, loss, or degradation settings.

## Proposed compatibility and raster pipeline

Add a generalized path without changing `ProbaVNIRPatchDataset`, its normalization, checkpoint schema, or evaluation functions until regression coverage exists.

### Data contract

Introduce a raster sample contract with:

- `data`: `[C,H,W]` numeric array/tensor preserving source bit depth and band order;
- `valid_mask`: explicit pixel validity and, when needed, per-band validity, including nodata/cloud/saturation masks;
- `band_schema`: ordered names/wavelengths, sensor, native GSD, units, processing level, scale/offset, and color interpretation;
- `geo`: CRS, affine transform, bounds, nodata value, and source tags when present;
- `source`: immutable path/record identity and checksums for manifests.

Keep model batches fixed-channel: one-channel grayscale/NIR configs, three-channel RGB configs, and distinct multispectral configs whose channel count and band order are declared in the checkpoint/config. Do not silently pad, drop, permute, or convert multispectral bands through `PIL.Image.convert("RGB")`.

### Format and radiometry handling

- **PNG:** Support grayscale/RGB and 8-bit/16-bit where encoded; inspect decoder mode and dtype rather than assuming 8-bit.
- **JPG/JPEG:** Treat as 8-bit display RGB/grayscale, potentially lossy, generally without geospatial metadata. Do not use it as quantitative reflectance truth unless the dataset protocol explicitly defines that use.
- **TIFF/GeoTIFF:** Use a raster-aware reader for band windows, dtype, masks, affine transform, CRS, nodata, scale/offset, and tags. Preserve input dtype and metadata. Add any geospatial reader as an optional dependency only after approval.
- Convert values to float only at the model boundary. Use metadata-defined scale/offset or a fixed, training-derived reversible normalization; serialize the normalization spec with the checkpoint. Never clip scientific data to an assumed 8-, 14-, or 16-bit maximum. Keep visualization stretch separate from inference and metrics.
- Represent no-data/cloud/saturation masks explicitly. Mask invalid pixels in reconstruction losses and per-band metrics; avoid filling values in the saved source imagery. Any temporary input fill should be deterministic and accompanied by the original mask.
- Align LR/reference by CRS and affine/scene metadata first. Estimate residual registration only from train data or predeclared geometry methods; report residual errors. Shape ratios alone do not prove co-registration.

### Large-scene tiled inference

1. Read geospatial windows lazily rather than materializing a full scene.
2. Choose an input tile size from an on-device memory pilot; start conservatively at 32–64 LR pixels for training and 64–128 LR pixels for inference on 4 GiB, batch size 1 and AMP where numerically safe. These are starting settings, not measured capacity guarantees. Use smaller tiles for 4x or multispectral batches.
3. Add a halo based on the model’s effective receptive field; run overlapping tiles; discard unreliable outer margins or blend the overlap with normalized raised-cosine weights. Verify tiled output against whole-image output on a small array and inspect seam/error maps. Do not assume a fixed overlap is sufficient for every model.
4. Pad only at scene edges using a documented boundary rule, crop padding after inference, and maintain exact output dimensions.
5. Write output as a new GeoTIFF with source CRS, bounds, band descriptions, and tags retained where valid; adjust affine pixel size for the predicted grid, preserve nodata/validity masks, and record model/checkpoint/normalization metadata. Do not overwrite the source. PNG/JPEG exports are display products and do not retain full georeferencing or scientific precision.
6. Clearly label predictions as model estimates; a finer pixel grid does not add verified ground detail or improve geolocation accuracy.

Safe fallbacks for unsupported bands:

- Default to a metadata-aware bilinear or bicubic resampling baseline on the requested target grid, preserving dtype/radiometry through float computation and converting back only when representable. Record the algorithm and output resolution.
- For a sensor’s own native multi-resolution bands, use a sensor-specific fusion/pansharpening method only when its assumptions and inputs are available; do not use RGB weights on SWIR, thermal, or arbitrary bands.
- If a band’s units, scale, wavelengths, masks, or reference mapping are unknown, return the input/resampled product with an explicit “no learned model available” status rather than silently generating a plausible-looking image.

## Geographic splits and leakage controls

Split by geographic unit before patch extraction: site/AOI first, then scene/tile and acquisition group. Keep all crops, overlapping windows, alternate LR revisits, duplicate/mosaic derivatives, and augmentations from a location in the same partition. Where adjacent AOIs can overlap or share spatial texture, use geographic buffers and assign by coordinates. Prefer an entire site or region for the final test set; use different sites for train/validation when the dataset has enough sites. If the dataset is too small, disclose the limited geographic generalization and never call a random tile split independent.

For multi-temporal input/reference data, group all acquisitions of an area across the same split. Record split units, seed, source IDs, and checksums in a versioned manifest. Keep validation for predeclared evaluation only, and never tune normalization, checkpoint choice, tile overlap, or loss weights on the held-out test geography.

## Storage, GPU, and runtime planning

### Storage

The inspected D: drive had **59.5 GiB free** at research time. Zenodo lists WorldStrat at 107.0 GB and current SEN2VENµS v2 at 139.5 GB; both archives alone exceed that free space, before extraction, temporary files, reports, and checkpoints. Do not attempt either full download on this drive. The current SEN2VENµS record is split by site; the smallest listed archive, FGMANAUS, is 121.2 MB. Confirm archive bytes, extracted size, and whether the desired bands/masks are inside before approving any subset download.

An uncompressed 4-band int16 sample needs approximately 0.125 MiB for a 128×128 LR tile plus 0.5 MiB for a 256×256 HR tile, or 0.625 MiB per paired tile before masks/metadata. 100,000 such tile pairs would therefore be about 61 GiB in raw tensor payload alone; compression and actual patch representation change this. This estimate is for one 2x pair, not a statement of dataset size. Manifests should store paths and checksums rather than duplicate image pixels.

### GPU memory and runtime

- Target the existing RTX 2050’s 4 GiB VRAM with batch size 1, mixed precision after numerical checks, gradient accumulation, 32 feature channels initially, and conservative LR crops. Start with 32 LR pixels for 2x supervised training and 16–32 for 4x; measure allocator peak and device-wide free memory because Windows display/driver use is outside PyTorch allocator statistics. Reduce patch size before changing model semantics if memory pressure occurs.
- The recorded NIR Task 006 run used 32×32 LR training crops and completed 100 epochs in 1,486.31 seconds; that is an observed result for the existing one-channel, 3x dataset/config only. It does not predict RGB or multispectral throughput. No Task 006A RGB model, raster reader, tile inference, or cross-sensor dataset has been benchmarked.
- There is no defensible end-to-end training duration until the approved subset, usable patch count, tile size, network capacity, and epoch/update schedule are known. Estimate after a train-only pilot of at least 100 steady-state updates: `planned_updates × measured_seconds_per_update`, plus validation, checkpoint, and data-loading overhead. Report the assumptions and an uncertainty range.
- No measured RTX 2050 inference throughput exists for these new models. Benchmark after warmup on fixed 256/512/1024-pixel scenes with representative channels, tile size, overlap, AMP setting, and output writer. Report median latency and pixels/second, including or separately timing raster I/O. Tiled image time is approximately tile count times tile latency plus overlap and I/O; do not advertise a speed until measured.

## Staged implementation roadmap

1. **Task 006B — generalized raster/data foundation:** Add typed raster metadata, PNG/JPEG/TIFF input contract, normalization specs, masks, band schemas, and synthetic-array tests. Preserve all current NIR APIs and verify old checkpoints restore. Do not fetch data.
2. **Approval gate — dataset subset:** Confirm intended non-commercial use for SEN2VENµS VENµS HR targets, choose site(s), verify disk space, archive checksums, and approve the exact download. Inventory source CRS/transform, masks, pairing, dtype, range, pair count, and residual alignment. Do not fetch WorldStrat full data on current free disk.
3. **Task 006C — manifests and geographic splits:** Create checksummed manifests and site/AOI-separated train/validation/test partitions before cutting overlapping patches. Preserve raw archives and source imagery; exclude both from Git.
4. **Task 006D — RGB and multispectral model interfaces:** Add separate RGB and fixed-band-count model configs/checkpoint namespaces and adapters for RGB-only pretrained models. Validate model load mapping and channel/scale shapes on CPU, then run a short CUDA memory pilot.
5. **Task 006E — train-only baseline:** Train a small reconstruction model on training sites only; save config, seeds, logs, masks, and checkpoints. Establish interpolation/bicubic and per-band masked metrics using a predeclared reflectance data range and alignment protocol.
6. **Task 006F — geographic holdout evaluation and tiled inference:** Evaluate only after model/config are frozen; reuse fixed IDs/masks for every model. Verify tiling seams, geospatial output metadata, runtime, and limitations. Consider adversarial or perceptual objectives only as separate, clearly reported research runs.

## Sources

- Copernicus Data Space, [Sentinel-2 bands and products](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2) and [Sentinel data terms](https://dataspace.copernicus.eu/terms-and-conditions).
- USGS, [Landsat 8/9 band designations and ground resolution](https://www.usgs.gov/faqs/what-are-band-designations-landsat-satellites) and [Collection 2 Level-1 data and usage terms](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-1-data).
- SpaceNet, [dataset catalog and summary](https://spacenet.ai/datasets/), [AWS registry license notice](https://registry.opendata.aws/spacenet/), and [SpaceNet 2 license page](https://spacenet.ai/spacenet-buildings-dataset-v2/).
- WorldStrat, [official dataset repository and license details](https://github.com/worldstrat/worldstrat), [Zenodo archive sizes](https://zenodo.org/records/6810792), and [dataset paper](https://arxiv.org/abs/2207.06418).
- SEN2VENµS, [current v2 GeoTIFF archive and per-site sizes](https://zenodo.org/records/14603764), [dataset paper and pair/mask/alignment details](https://www.mdpi.com/2306-5729/7/7/96), and [license correction](https://www.mdpi.com/2306-5729/8/3/51).
- Existing PROBA-V dataset/model boundary is documented in this repository’s [architecture](architecture.md), [methodology](methodology.md), and [Task 006 training report](task006-esrgan-training.md).
- Real-ESRGAN, [official repository/model options](https://github.com/xinntao/Real-ESRGAN) and [method paper/limitations](https://arxiv.org/abs/2107.10833); ESRGAN, [architecture paper](https://arxiv.org/abs/1809.00219); SwinIR, [official repository/data/license](https://github.com/JingyunLiang/SwinIR) and [paper](https://arxiv.org/abs/2108.10257).

## Decision requested after Task 006A

No download or implementation beyond this research document has been started. The next approval should specify whether the VENµS non-commercial reference terms are acceptable and authorize either (a) only the smallest SEN2VENµS site archive for inspection or (b) Task 006B compatibility implementation without data download. The full SEN2VENµS and WorldStrat archives exceed current free D: storage.
