"""Prepare a small deterministic, scene-level training/validation subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from satvision_ai.probav import (
    OFFICIAL_ARCHIVE_MD5,
    OFFICIAL_ARCHIVE_SIZE,
    OFFICIAL_RECORD_URL,
    discover_scenes,
    md5_file,
    prepare_subset,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/probav"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/probav_subset"))
    parser.add_argument("--band", choices=("NIR", "RED"), default="NIR")
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest-path", type=Path, default=Path("data/manifests/probav_subset_manifest.json"))
    parser.add_argument("--archive-path", type=Path, default=Path("data/downloads/probav_data.zip"))
    parser.add_argument("--eligibility-report", type=Path, default=Path("reports/generated/probav_dataset_analysis.json"))
    args = parser.parse_args()
    if not args.archive_path.is_file():
        parser.error(f"verified source archive not found: {args.archive_path}")
    actual_md5 = md5_file(args.archive_path)
    if args.archive_path.stat().st_size != OFFICIAL_ARCHIVE_SIZE or actual_md5.lower() != OFFICIAL_ARCHIVE_MD5:
        parser.error(
            f"source archive verification failed: {args.archive_path} "
            f"(size={args.archive_path.stat().st_size}, md5={actual_md5})"
        )
    if not args.eligibility_report.is_file():
        parser.error(f"dataset analysis report not found: {args.eligibility_report}; run scripts/analyze_probav.py first")
    try:
        analysis_report = json.loads(args.eligibility_report.read_text(encoding="utf-8"))
        eligible_ids = analysis_report["eligible_labeled_nir_train_scene_ids"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"cannot read eligible scene IDs from {args.eligibility_report}: {exc}")
    try:
        result = prepare_subset(
            args.data_root,
            args.output_dir,
            args.band,
            args.scenes,
            args.validation_fraction,
            args.seed,
            eligible_scene_ids=eligible_ids,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Subset preparation failed: {exc}\n")
    scenes = {scene.scene_id: scene for scene in discover_scenes(args.data_root, args.band, "train")}
    scene_records = []
    for split_name, scene_ids in result.items():
        for scene_id in scene_ids:
            scene = scenes[scene_id]
            copied_dir = args.output_dir / split_name / args.band.upper() / scene_id
            files = []
            for file_path in sorted(copied_dir.glob("*.png")):
                source_file = scene.directory / file_path.name
                source_sha256 = sha256_file(source_file)
                copied_sha256 = sha256_file(file_path)
                if source_sha256 != copied_sha256:
                    raise RuntimeError(f"source/copy SHA-256 mismatch: {source_file} -> {file_path}")
                files.append({
                    "file": file_path.name,
                    "size_bytes": file_path.stat().st_size,
                    "source_sha256": source_sha256,
                    "sha256": copied_sha256,
                    "copy_matches_source": True,
                })
            scene_records.append({
                "scene_id": scene_id,
                "split": split_name,
                "source_path": scene.directory.relative_to(args.data_root).as_posix(),
                "lr_observation_count": len(scene.lr_frames),
                "files": files,
            })
    manifest = {
        "schema_version": 1,
        "dataset": "ESA PROBA-V Super-Resolution",
        "source_record": OFFICIAL_RECORD_URL,
        "archive": {
            "name": "probav_data.zip",
            "verified_size_bytes": args.archive_path.stat().st_size,
            "verified_md5": actual_md5,
        },
        "band": args.band.upper(),
        "subset_output": args.output_dir.as_posix(),
        "selection": {
            "method": "random sample without replacement from dataset-analysis eligible labeled scenes",
            "seed": args.seed,
            "requested_scene_count": args.scenes,
            "validation_fraction": args.validation_fraction,
            "eligibility_report": args.eligibility_report.as_posix(),
        },
        "scene_level_split": True,
        "train_scene_ids": result["train"],
        "validation_scene_ids": result["validation"],
        "no_scene_overlap": set(result["train"]).isdisjoint(result["validation"]),
        "source_pngs_copied_without_pixel_conversion": True,
        "scenes": scene_records,
    }
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "manifest": str(args.manifest_path), **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
