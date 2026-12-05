# Architecture notes

The `satvision_ai` package separates scientific data handling, evaluation, models, and training:

- `probav.py`, `evaluation.py`, and `metrics.py` provide archive/scenes and the Task 004 metric protocol.
- `torch_data.py` reads only scene IDs declared in the dataset manifest and makes deterministic LR/HR samples.
- `models/rrdbnet.py` implements RDB, RRDB, and the single-channel PixelShuffle generator.
- `normalization.py` owns the reversible uint16 DN scaling used by datasets and model evaluation.
- `losses.py` implements valid-pixel masked L1; `training.py` handles AMP, accumulation, logging, deterministic state, and checkpoints.
- `model_evaluation.py` calls the same LR selector, nearest-projected quality mask, and `masked_metrics` function as Task 004.
- `scripts/` contains thin command-line entry points; configs are JSON and outputs use ignored local paths.

The initial model is deliberately modest for a 4 GiB GPU (32 features, 16 growth channels, three RRDBs). Dataset splits are scene-level; the smoke-test mode constructs only the training split and never instantiates a validation dataset. Normal supervised runs can log validation masked L1, but there is no automated hyperparameter search, early stopping, or checkpoint selection from validation results. The model is a reconstruction generator only: no discriminator or adversarial loss is implemented.

FastAPI, Next.js, MLflow, and Docker remain future interfaces, not part of this codebase.
