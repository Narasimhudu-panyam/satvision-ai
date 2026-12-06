"""Run tiled Real-ESRGAN x4 inference on an 8-bit RGB PNG or JPEG."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from satvision_ai.rgb_inference import (
    MODEL_NAME,
    load_realesrgan_rgb,
    read_rgb_image,
    sha256_file,
    upscale_rgb_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints/realesrgan/realesr-general-x4v3.pth")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"), default="auto")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--tile-pad", type=int, default=34)
    args = parser.parse_args()
    sidecar = args.output.with_suffix(args.output.suffix + ".json")
    if sidecar.exists():
        raise FileExistsError(f"refusing to overwrite existing inference metadata: {sidecar}")
    decoded = read_rgb_image(args.input)
    load_started = time.perf_counter()
    model = load_realesrgan_rgb(args.weights)
    model_load_seconds = time.perf_counter() - load_started
    result_path, stats = upscale_rgb_file(
        args.input,
        args.output,
        model,
        device=args.device,
        tile_size=args.tile_size,
        tile_pad=args.tile_pad,
    )
    metadata = {
        "model_name": MODEL_NAME,
        "weights_path": str(args.weights),
        "weights_sha256": sha256_file(args.weights),
        "source_path": str(args.input),
        "source_format": decoded.image_format,
        "source_shape_hwc": list(decoded.rgb.shape),
        "output_path": str(result_path),
        "output_shape_hwc": [decoded.rgb.shape[0] * 4, decoded.rgb.shape[1] * 4, 4 if decoded.alpha is not None else 3],
        "scale": 4,
        "model_load_seconds": model_load_seconds,
        "inference": stats.__dict__,
        "display_rgb_only": True,
        "scientific_or_multispectral_input_supported": False,
        "contains_geospatial_metadata": False,
    }
    sidecar.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
