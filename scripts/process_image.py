"""Run the Task 006D unified image-processing engine on one local image."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from satvision_ai.unified_processing import process_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument(
        "--model",
        choices=("auto", "interpolation", "bicubic", "realesrgan_rgb", "rrdbnet_nir", "esrgan_nir"),
        default="auto",
    )
    parser.add_argument("--confirm-nir", action="store_true", help="explicitly identify an untagged single-band image as NIR")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--halo", type=int, default=34)
    parser.add_argument("--reference", type=Path, help="optional aligned reference; enables PSNR/SSIM/MAE")
    parser.add_argument("--reference-data-range", type=float)
    parser.add_argument("--result-json", type=Path, help="optional JSON result summary path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.result_json and args.result_json.exists():
        raise FileExistsError(f"refusing to overwrite result JSON: {args.result_json}")
    if args.result_json and args.result_json.resolve() in {
        args.input.resolve(),
        args.output.resolve(),
        args.reference.resolve() if args.reference else Path.cwd(),
    }:
        raise ValueError("result JSON path must differ from image input, output and reference paths")
    result = process_image(
        args.input,
        args.output,
        scale=args.scale,
        model=args.model,
        confirm_nir=args.confirm_nir,
        device=args.device,
        tile_size=args.tile_size,
        halo=args.halo,
        reference_path=args.reference,
        reference_data_range=args.reference_data_range,
    )
    def json_safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        return value

    output = json.dumps(json_safe(result.to_dict()), indent=2, allow_nan=False)
    print(output)
    if args.result_json:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
