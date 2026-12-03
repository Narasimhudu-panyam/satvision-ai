"""Analyze the extracted real PROBA-V archive; this does not run model evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from satvision_ai.dataset_analysis import analyze_dataset, write_analysis_reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/probav"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/generated"))
    args = parser.parse_args()
    try:
        report = analyze_dataset(args.data_root, progress=lambda message: print(message, flush=True))
        paths = write_analysis_reports(report, args.report_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset analysis failed: {exc}\n")
    print(f"Scanned {report['scene_count']} scene directories across train/test and RED/NIR.")
    print(f"Eligible labeled NIR training scenes: {len(report['eligible_labeled_nir_train_scene_ids'])}")
    print("Reports:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
