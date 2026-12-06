# Architecture notes

The `satvision_ai` package separates scientific data handling, evaluation, models, and training:

- `probav.py`, `evaluation.py`, and `metrics.py` provide archive/scenes and the Task 004 metric protocol.
- `torch_data.py` reads only scene IDs declared in the dataset manifest and makes deterministic LR/HR samples.
- `models/rrdbnet.py` implements RDB, RRDB, and the single-channel PixelShuffle generator.
- `normalization.py` owns the reversible uint16 DN scaling used by datasets and model evaluation.
- `losses.py` implements valid-pixel masked L1; `training.py` handles AMP, accumulation, logging, deterministic state, and checkpoints.
- `model_evaluation.py` calls the same LR selector, nearest-projected quality mask, and `masked_metrics` function as Task 004. Model values are not clipped; valid non-finite output fails rather than changing mask coverage.
- `models/discriminator.py` implements a single-channel patch discriminator and projects the valid-pixel mask through its 63x63 receptive field.
- `gan_losses.py` and `gan_training.py` provide masked relativistic losses, masked discriminator inputs, mixed-precision updates, gradient checks, and checkpoint resume state. The GAN CLI requires a SHA-256 verified completed pretraining marker.
- `comparison_visualization.py` and `scripts/evaluate_task006.py` generate Task 004 protocol comparisons after the pretraining marker is verified; an adversarial marker is optional.
- `scripts/` contains thin command-line entry points; configs are JSON and outputs use ignored local paths.

The initial generator is deliberately modest for a 4 GiB GPU (32 features, 16 growth channels, three RRDBs). Its Phase 1 masked-L1 pretraining, approved 50-epoch Phase 2 adversarial run, and fixed-protocol Phase 3 comparison are complete. Dataset splits are scene-level; both training stages construct only the train split, while evaluation loads the three held-out scenes only after training. There is no automated hyperparameter search, early stopping, or checkpoint selection from validation results.

FastAPI, Next.js, MLflow, and Docker remain future interfaces, not part of this codebase.
