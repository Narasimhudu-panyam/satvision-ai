# Evaluation reports

Run `scripts/evaluate_baseline.py` to produce per-scene and pooled aggregate CSV, JSON, and Markdown reports under `generated/`. By default the CLI evaluates the Task 003 NIR validation scenes and writes labeled bicubic comparison PNGs plus JSON sidecars under `visualizations/`. The reports include LR/HR mask coverage, effective valid-pixel coverage, selected LR frame, metric protocol, and execution time. Only actual image evaluations create result reports; synthetic unit tests do not create satellite evaluation reports.
