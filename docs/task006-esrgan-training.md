# Task 006: RRDBNet pretraining and ESRGAN-inspired training

## Scope and approval gate

Task 006 uses the Task 003 NIR manifest split and Task 004 metric protocol. The configured generator is the 642,337-parameter, single-channel 3x RRDBNet. The existing Task 005 one-step smoke checkpoint is not pretrained output and is rejected as an adversarial initialization because it has no completed-run marker.

Run `scripts/train_rrdbnet.py --pilot-steps 8 --device cuda` first. It creates a bounded pilot on training scenes only and writes observed timing/memory plus a linear 100-epoch runtime estimate. Review the pilot and obtain approval before a prolonged run. No complete pretraining or adversarial training is started as part of producing the pilot. Task 006 reports and checkpoints are ignored by Git.

## Generator pretraining

The Task 006 pretraining configuration is `configs/task006_pretraining.json`, separate from the Task 005 config to preserve its default output paths. It uses 32x32 LR patches, batch size 1, 4-step gradient accumulation, mixed precision on CUDA, seed 42, 100 epochs, Adam, and masked L1. Only the 9 training scenes are loaded by default. No validation loader is instantiated. Epoch logs include normalized masked L1, learning rate, train scenes/observations, elapsed time, gradient statistics, and CUDA memory peaks. Resumable named snapshots are saved every 10 epochs, with a latest-checkpoint copy. Resume with the same config/device and `--resume checkpoints/task006_rrdbnet_pretrained.pt`.

A SHA-256 completion marker is written only when all configured epochs finish. The marker records the checkpoint hash, training scene IDs, config, epoch and optimizer step. A partial run or pilot does not qualify for GAN initialization.

### Completed Phase 1 run

The approved 100-epoch run started from seed 42 initialization, not the Task 005 smoke checkpoint or pilot weights. It used CUDA mixed precision, batch size 1, four-step gradient accumulation, and the 9 training scenes only. It completed 4,997 optimizer updates with final normalized training masked-L1 0.0124990825. Three isolated non-finite FP16 gradient updates were skipped at epochs 41, 53, and 93 while GradScaler lowered its scale; no persistent instability condition was reached. Summed epoch timings were 1,486.31 seconds (24m 46s). PyTorch-reported peak allocator use was 25,677,312 bytes allocated and 48,234,496 bytes reserved; this is allocator telemetry, not total device-wide VRAM use.

The final checkpoint restored both generator and optimizer state at epoch 100 (global step 4,997). It is `checkpoints/task006_rrdbnet_pretrained.pt`; ten-epoch snapshots are retained as `checkpoints/task006_rrdbnet_pretrained_epoch_NNNN.pt`. The completion marker records its SHA-256. The 100-epoch JSONL log and actual curve are `reports/generated/task006_rrdbnet_pretraining.jsonl` and `reports/visualizations/task006_rrdbnet_pretraining_curve.png`.

## Masked adversarial stage

`configs/esrgan.json` starts from the completed generator checkpoint, batch size 1, 4-step accumulation, CUDA mixed precision and a single-channel four-stage PatchGAN. No RGB VGG or ImageNet perceptual loss is used. The generator objective is `1.0 * masked_L1 + 0.001 * relativistic_generator_BCE`; the reconstruction coefficient of 1.0 keeps the supervised NIR target as the primary objective, while the small 0.001 adversarial coefficient is a conservative starting value so discriminator feedback is secondary. The discriminator relativistic BCE has coefficient 1.0, its standard unscaled objective. These are fixed initial research settings, not validation-tuned values.

The discriminator uses unpadded 3x3 convolutions whose total receptive field is 63x63. A logit is valid only when every pixel in this receptive field is valid under the HR-SM and projected LR-QM intersection. Invalid HR and generated pixels are replaced with the same per-patch median before discriminator evaluation. Patches with no valid discriminator logits update the generator through masked L1 only; an epoch with no discriminator updates fails with an actionable message. Generator and discriminator gradients are unscaled, checked for finiteness, and clipped. On AMP overflow, both optimizers skip that accumulated update, gradients are cleared, and GradScaler's scale is halved; three consecutive overflows stop the run. Non-finite gradients without AMP stop immediately. Resumable checkpoints include both networks, both optimizers, scaler, Torch/CUDA/Python/NumPy RNG and DataLoader RNG state, and the hash of the required pretraining checkpoint. The configured five-epoch cadence writes immutable named snapshots and updates the latest checkpoint.

Before any prolonged adversarial run, use the bounded GPU pilot. It starts from the verified pretrained checkpoint, stops after eight optimizer-update attempts (including skipped AMP attempts), writes to pilot-only paths, verifies restored generator/discriminator/optimizer states, and never writes an adversarial completion marker:

```powershell
.\.venv\Scripts\python.exe scripts/train_esrgan.py `
  --config configs/esrgan.json `
  --base-config configs/rrdbnet.json `
  --device cuda `
  --pilot-steps 8 `
  --checkpoint checkpoints/task006_esrgan_pilot.pt `
  --log reports/generated/task006_esrgan_pilot.jsonl
```

The pilot reports masked reconstruction loss, generator and discriminator relativistic losses, skipped adversarial patches, AMP overflows, CUDA allocator peaks, and elapsed time. Its 50-epoch runtime estimate extrapolates from the observed pilot-update throughput and the configured dataset/accumulation schedule; it is an estimate, not a commitment. Review that evidence and obtain explicit approval before running the full configured adversarial training command. Pilot checkpoints are marked as pilot-only and are rejected by the normal resume path.

#### Bounded GPU pilot result

The completed eight-update pilot processed 32 training patches from the nine-scene train split (7 distinct train scenes happened to appear in this short shuffled sample). It measured normalized masked reconstruction L1 **0.01382749**, generator RaGAN loss **0.69315437**, and discriminator RaGAN loss **0.69314000**. Nine patches had no fully valid discriminator receptive field and therefore used reconstruction-only generator updates; the other 23 patches contributed discriminator/adversarial losses. No AMP overflow occurred; all eight optimizer updates completed. CUDA allocator peaks were **35,342,336 bytes allocated / 58,720,256 bytes reserved**. The training function took **4.601 seconds** including pilot checkpoint writing.

At 198 train observations and accumulation 4, the configured 50 epochs imply 50 optimizer updates per epoch, or 2,500 updates. Linear scaling from the eight measured updates estimates **1,437.79 seconds (about 23m 58s)**. This short pilot estimate has high throughput uncertainty and is not a quality result. The pilot checkpoint restored generator, discriminator, and both optimizer states successfully. The Phase 1 checkpoint SHA-256 still matches its completion marker, and no adversarial completion marker was produced. The pilot JSONL is `reports/generated/task006_esrgan_pilot.jsonl`; the pilot-only checkpoint is `checkpoints/task006_esrgan_pilot.pt`.

Before adversarial training, `scripts/check_gan_training_masks.py` inspects one deterministic epoch-0 crop per training observation. It reports how many crops have at least one fully valid discriminator logit; this does not train models or inspect validation masks, and later random crops can have different coverage.

The measured epoch-0 preflight found valid discriminator logits in **160 of 198** training observation crops; **38** patches had no valid logit and will receive masked-L1-only generator updates. This is a crop-level mask-support check, not a model result. The machine-readable output is `reports/generated/task006_gan_mask_preflight.json`.

GAN checkpoints are saved every five completed epochs and at the final epoch. An interrupted run can be resumed from the latest checkpoint or a named snapshot with the same configuration; work after the latest checkpoint must be repeated. Completion markers are SHA-256 checked before model evaluation. Epoch logs include generator total loss, masked reconstruction loss, generator/discriminator RaGAN components, skipped adversarial patches, AMP-overflow skips, GPU memory peaks and elapsed time.

## Final evaluation

`scripts/evaluate_task006.py` requires the completed pretraining marker. In Phase 1, it compares bicubic with pretrained RRDBNet; a completed adversarial marker may be supplied later to add ESRGAN. It verifies checkpoint hashes, uses the three Task 004 validation scenes, and checks selected LR frame names against the saved Task 004 real-data report. Every evaluated method uses the identical LR frame, projected LR-QM/HR-SM valid mask, and fixed `data_range=65535`. PSNR/MAE are pooled across valid pixels; SSIM is pooled across fully valid 7x7 windows. The bicubic recomputation must match the Task 004 report before learned comparison files are emitted.

Neural predictions are not clipped. Finite outputs outside the reference code range are retained in error metrics; non-finite outputs on a valid pixel fail evaluation rather than shrinking model-specific coverage. The metric formulas, selected observations, masks, data range and pooling match Task 004. Visualization stretches and error colors affect display only. HR is source reference imagery, while RRDBNet/ESRGAN panels are generated estimates and not scientifically verified ground truth. No registration correction is applied, and PROBA-V's multi-observation nature is reduced to the same single selected observation used by Task 004.

The completed Phase 1 comparison exactly reproduced Task 004's pooled bicubic baseline (38.875649 dB PSNR, 0.954982 SSIM, 584.079692 DN MAE). Pretrained RRDBNet scored 39.515650 dB PSNR, 0.950118 SSIM, and 539.631394 DN MAE across 412,677 valid pixels. Thus pooled PSNR increased by 0.640002 dB and MAE decreased by 44.448298 DN, while SSIM decreased by 0.004865. Scene-level changes differ, so this is a mixed result rather than a uniform improvement. Full CSV/JSON/Markdown results are in `reports/generated/task006_model_comparison.*`; actual comparisons for `imgset0626`, `imgset0708`, and `imgset0822` are in `reports/visualizations/task006/`. Adversarial training was not run.

Training curves are rendered from JSONL epoch records by `scripts/plot_training_curves.py`. The curve tool does not synthesize missing epochs or validation values. A one-point pilot plot is explicitly labeled as a pilot record rather than a completed training curve.

## Synthetic verification

The GAN component tests use synthetic tensors and a one-patch CPU optimization to verify shapes, mask propagation, masked relativistic losses, finite gradients, and weights-only checkpoint writing. These tests are software checks, not satellite-image results and do not produce real-data metrics.

## Completed Phase 2 training and Phase 3 evaluation

The approved 50-epoch CUDA run used the Phase 1 checkpoint with SHA-256 `5b815ffe71ef50e9098b6191f3d886df783e2d0e07c033d9c2fb519a35d4634f`. It trained only on the 9 manifest training scenes, completed 2,496 successful optimizer steps out of 2,500 attempts, and took 1,678.06 seconds in the training function. Initial/final masked reconstruction L1 was 0.01197064 / 0.01193385; initial/final generator total loss was 0.01253076 / 0.01253861. Four isolated AMP overflows were skipped (one generator, three discriminator); none were consecutive. Peak PyTorch allocator use was 35,342,336 bytes allocated / 58,720,256 reserved. The final checkpoint restored both networks and optimizers successfully and has SHA-256 `8d18e79b8e104ecc7e6c2601dad9413965ace6ed03f9985cc0ee260df5f2cdbe`.

The fixed Task 004 evaluation produced these pooled metrics over 412,677 valid pixels:

| Model | PSNR (dB) | SSIM | MAE (DN) |
|---|---:|---:|---:|
| Bicubic | 38.875649 | 0.954982 | 584.079692 |
| RRDBNet pretrained | 39.515650 | 0.950118 | 539.631394 |
| ESRGAN-inspired | 38.723054 | 0.955832 | 608.145985 |

ESRGAN improved pooled SSIM by 0.000850 over bicubic, but PSNR fell by 0.152595 dB and MAE rose by 24.066293 DN. Against pretrained RRDBNet, SSIM increased by 0.005715, while PSNR fell by 0.792597 dB and MAE rose by 68.514591 DN. Per-scene scores and deltas are in `reports/generated/task006_phase2/task006_final_report.md`; the CSV/JSON/Markdown metric files and actual comparison figures are in the same Phase 2 report/visualization directories. The 50-epoch loss plot is `reports/visualizations/task006_esrgan_training_curve.png`.
