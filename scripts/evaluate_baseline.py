"""Evaluate the single-observation bicubic baseline on labeled PROBA-V scenes."""

from __future__ import annotations

import argparse
from pathlib import Path

from satvision_ai.evaluation import evaluate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/probav_subset"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--band", choices=("NIR", "RED"), default="NIR")
    parser.add_argument("--report-dir", type=Path, default=Path("reports/generated"))
    parser.add_argument("--data-range", type=float, default=65535.0)
    args = parser.parse_args()
    if args.data_range <= 0:
        parser.error("--data-range must be positive")
    try:
        results = evaluate_dataset(args.data_root, args.report_dir, args.split, args.band, args.data_range)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Baseline evaluation failed: {exc}\n")
    print(f"Evaluated {len(results)} real scenes. Reports written to {args.report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
