# Phase 1 methodology

## Data partitioning

Only ESA's labeled `train` partition is split. Scene IDs are sorted, shuffled with a local `random.Random(seed)`, and assigned whole to train or validation. LR observations from a scene never cross the split. The validation subset must contain at least two scenes to create non-empty train and validation partitions.

## Baseline and metrics

The single-LR baseline chooses the LR frame whose QM map contains the most clear pixels (filename order breaks ties), applies bicubic interpolation in floating point, and clips to the explicit reflectance interval `[0, data_range]`. Its valid metric mask is `HR_SM == 1` intersected with nearest-neighbor-upsampled `LR_QM == 1`, plus finite prediction/reference values. PSNR and MAE are per-pixel masked. SSIM uses 7×7 local windows and includes only windows where every pixel is valid. SSIM reports an error when fewer than one complete valid window exists.

The output image dimensions match the HR reference grid; this is not proof of spatial co-registration. No registration correction, ensemble across LR observations, or multi-image fusion is performed. Reports describe the experiment and scope. They are emitted only for successfully evaluated real input scenes. Unit tests use generated arrays and do not produce or claim satellite results.
