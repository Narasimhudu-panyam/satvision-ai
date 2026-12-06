# Phase 1 and Task 004 methodology

## Data partitioning

Only ESA's labeled `train` partition is split. Scene IDs are sorted, shuffled with a local `random.Random(seed)`, and assigned whole to train or validation. LR observations from a scene never cross the split. The validation subset must contain at least two scenes to create non-empty train and validation partitions.

## Baseline and metrics

The single-LR baseline chooses the LR frame whose QM map contains the most clear pixels (lexical filename order breaks ties). Selection uses only the per-observation quality mask, not validation metrics. Bicubic interpolation produces float32 at the HR dimensions and is not clipped. The input and output are checked against a fixed, explicit metric range; Task 004 uses `[0, 65535]`, the full uint16 code range. This preserves observed values above the nominal 14-bit ceiling and does not derive a range from the validation scenes.

The valid metric mask is `HR_SM == 1` intersected with nearest-neighbor-upsampled `LR_QM == 1`, plus finite prediction/reference values. The mask is projected using the nominal exact 3x raster shape ratio; this projection is not evidence of geospatial co-registration. PSNR and MAE are computed over valid pixels. SSIM uses 7x7 population-moment windows and includes only windows where every pixel is valid. SSIM reports an error when fewer than one complete valid window exists.

Task 004 reports each scene separately and an aggregate pooled over the evaluated scenes: PSNR is computed from pooled valid-pixel MSE, MAE is weighted by valid pixel count, and SSIM is weighted by the number of fully valid windows. Comparison figures use a shared display-only stretch and a p99 absolute-error display scale; these operations do not affect source arrays or metric values.

The output image dimensions match the HR reference grid; this is not proof of spatial co-registration. PROBA-V is a multi-observation task, while Task 004 is a single-observation baseline. No registration correction, ensemble across LR observations, or multi-image fusion is performed. Reports describe the experiment and scope. They are emitted only for successfully evaluated real input scenes. Unit tests use generated arrays and do not produce or claim satellite results.

## Task 005 supervised generator protocol

The manifest determines which entire scenes belong to train and validation. The training dataset pairs every declared LR observation with its scene's HR image; it never moves observations across the manifest split. LR masks are nearest-neighbor projected to the HR grid, and the training loss mask is the intersection of projected LR QM clear pixels and HR SM clear pixels. This uses the nominal 3x raster relation and does not compensate for or prove image registration.

Training crops are sampled in LR coordinates, then mapped to HR coordinates by multiplying each origin and extent by three. A configurable minimum valid-pixel fraction rejects unusable crops. Masked LR input DN values are replaced in the model input with the patch's clear-pixel median; this avoids feeding masked values directly into convolutions. The source PNG and its stored pixels are not modified. The LR mask is returned separately for auditing but the generator remains single-channel.

DN values use the reversible fixed transform `normalized = DN / 65535`; model outputs are mapped back with `DN = normalized * 65535` and are not clipped. Float32 normalization has ordinary floating-point rounding. The masked L1 objective is averaged over valid pixels only. Gradient accumulation weights microbatches by their valid-pixel count; CUDA uses FP16 autocast and GradScaler when enabled. Checkpoints include model, optimizer, scaler, epoch/step and Torch/DataLoader generator state, are written atomically, and are loaded with `weights_only=True`.

Task 005's one-step smoke mode uses a training-only loader, skips validation dataset construction, performs one optimizer update, checks finite nonzero gradients, and reloads the checkpoint to compare model outputs and restore optimizer state. This is an implementation test, not model training for quality, and its one-batch loss is not comparable to Task 004 PSNR/SSIM/MAE. Future learned-model metric evaluation is implemented through `model_evaluation.evaluate_model_scene`, which reuses Task 004's quality-based LR selection, valid mask, data range and metric function without prediction clipping.

## Task 006 pretraining and adversarial scope

The pretraining pilot is an eight-optimizer-update throughput/memory measurement on the manifest training split. It is not a quality result and cannot write a pretraining completion marker. The completed 100-epoch masked-L1 run used only train scenes for optimization; validation was not loaded for epoch-level selection or tuning. Its final checkpoint was initialized from the configured seed, rather than from pilot weights.

The GAN stage requires a complete pretraining marker and matching checkpoint SHA-256. Its patch discriminator is single-channel, and a logit contributes only when its full receptive field lies on valid HR pixels. Real and generated discriminator inputs receive the same median fill in invalid positions. Generator loss combines masked L1 with a small relativistic adversarial term; no RGB perceptual network is applied to NIR. The initial adversarial weight is an unvalidated starting value.

The Task 006 model comparison requires a SHA-256 verified pretraining marker and optionally accepts an adversarial completion marker. It uses the Task 004 validation frame IDs and masks, and fails if the bicubic recomputation does not reproduce the saved Task 004 per-scene values. Validation data is evaluated for comparison, not used to select training settings. Visual outputs are estimates; generated details are not geospatially registered or scientifically verified against an independent sensor reference. Phases 1 and 2 have completed; Phase 3 evaluated all three methods under the fixed protocol.
