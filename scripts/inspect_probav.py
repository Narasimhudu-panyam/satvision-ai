"""Inspect NIR/RED PROBA-V scene structure without changing source imagery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from satvision_ai.probav import discover_scenes, inspect_scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/probav"))
    parser.add_argument("--band", choices=("NIR", "RED"), default="NIR")
    parser.add_argument("--split", choices=("train", "test", "validation"), default="train")
    args = parser.parse_args()
    try:
        scenes = discover_scenes(args.data_root, args.band, args.split)
        findings = []
        for scene in scenes:
            errors = inspect_scene(scene)
            clear_counts: dict[str, int | None] = {"HR_SM": None}
            if scene.hr_mask is not None:
                with Image.open(scene.hr_mask) as mask_image:
                    clear_counts["HR_SM"] = int(np.count_nonzero(np.asarray(mask_image) == 1))
            lr_counts: dict[str, int | None] = {}
            for frame in scene.lr_frames:
                mask_path = scene.lr_mask(frame)
                if mask_path.is_file():
                    with Image.open(mask_path) as mask_image:
                        lr_counts[frame.name] = int(np.count_nonzero(np.asarray(mask_image) == 1))
                else:
                    lr_counts[frame.name] = None
            findings.append({
                "scene": scene.scene_id,
                "lr_observations": len(scene.lr_frames),
                "clear_pixels_from_status_maps": {"HR_SM": clear_counts["HR_SM"], "LR_QM": lr_counts},
                "issues": errors,
            })
        print(json.dumps({"root": str(args.data_root), "band": args.band, "split": args.split, "scenes": findings}, indent=2))
        invalid = sum(bool(item["issues"]) for item in findings)
        print(f"Inspected {len(scenes)} scenes; {invalid} have structural issues.")
        return 1 if invalid else 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset inspection failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
