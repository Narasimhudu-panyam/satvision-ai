"""Render display-only imagery samples from labeled PROBA-V scenes."""

from __future__ import annotations

import argparse
from pathlib import Path

from satvision_ai.probav import discover_scenes, inspect_scene
from satvision_ai.visualization import create_scene_visualization


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/probav_nir_12"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--band", choices=("NIR",), default="NIR")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/visualizations"))
    args = parser.parse_args()
    try:
        scenes = discover_scenes(args.data_root, args.band, args.split)
        for scene in scenes:
            issues = inspect_scene(scene)
            if issues:
                raise ValueError(f"scene {scene.scene_id} is not displayable: {'; '.join(issues)}")
        paths = []
        for scene in scenes:
            path = args.output_dir / f"probav_{args.band.lower()}_{scene.scene_id}_visualization.png"
            create_scene_visualization(scene, path)
            paths.append(path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Visualization generation failed: {exc}\n")
    print(f"Created {len(paths)} display-only samples from real PROBA-V source imagery:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
