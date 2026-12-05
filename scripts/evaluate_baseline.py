"""Evaluate the single-observation bicubic baseline on labeled PROBA-V scenes."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from satvision_ai.evaluation import evaluate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/probav_nir_12"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--band", choices=("NIR", "RED"), default="NIR")
    parser.add_argument("--report-dir", type=Path, default=Path("reports/generated"))
    parser.add_argument("--visualization-dir", type=Path, default=Path("reports/visualizations"))
    parser.add_argument(
        "--scene-ids",
        nargs="+",
        default=["imgset0626", "imgset0708", "imgset0822"],
        help="scene IDs in evaluation order (default: Task 003 NIR validation scenes)",
    )
    parser.add_argument("--data-range", type=float, default=65535.0)
    args = parser.parse_args()
    if not math.isfinite(args.data_range) or args.data_range <= 0:
        parser.error("--data-range must be finite and positive")
    started = time.perf_counter()
    try:
        results = evaluate_dataset(
            args.data_root,
            args.report_dir,
            args.split,
            args.band,
            args.data_range,
            scene_ids=args.scene_ids,
            comparison_dir=args.visualization_dir,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Baseline evaluation failed: {exc}\n")
    print(f"Evaluated {len(results)} real scenes. Reports written to {args.report_dir}")
    print(f"Comparison figures written to {args.visualization_dir}")
    print(f"Total command runtime: {time.perf_counter() - started:.6f} s")
    for row in results:
        print(
            f"{row['scene_id']} ({row['lr_frame']}): PSNR={row['psnr']:.6f} dB, "
            f"SSIM={row['ssim']:.6f}, MAE={row['mae']:.6f} DN, "
            f"valid={row['valid_pixel_percent']:.4f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
