"""Inspect deterministic training-patch support for fully valid discriminator logits."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from satvision_ai.models.discriminator import DiscriminatorConfig, NIRPatchDiscriminator
from satvision_ai.torch_data import ProbaVNIRPatchDataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=Path("configs/task006_pretraining.json"))
    parser.add_argument("--gan-config", type=Path, default=Path("configs/esrgan.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        base: dict[str, Any] = json.loads(args.base_config.read_text(encoding="utf-8"))
        gan: dict[str, Any] = json.loads(args.gan_config.read_text(encoding="utf-8"))
        data = base["data"]
        settings = base["training"]
        dataset = ProbaVNIRPatchDataset(
            data_root=Path(data["data_root"]),
            manifest_path=Path(data["manifest_path"]),
            split="train",
            patch_size_lr=int(data["patch_size_lr"]),
            seed=int(settings["seed"]),
            scale=float(data["normalization_scale"]),
            min_valid_fraction=float(data["min_valid_fraction"]),
            verify_hashes=bool(data.get("verify_hashes", True)),
        )
        discriminator = NIRPatchDiscriminator(DiscriminatorConfig(**gan["discriminator"]))
        counts: list[int] = []
        scene_counts: dict[str, list[int]] = defaultdict(list)
        for index in range(len(dataset)):
            sample = dataset[index]
            mask = sample["valid_mask"].unsqueeze(0)
            logits = discriminator.valid_logit_mask(mask)
            count = int(logits.sum().item())
            counts.append(count)
            scene_counts[str(sample["scene_id"])].append(count)
        has_logits = sum(count > 0 for count in counts)
        report = {
            "purpose": "training-split mask preflight only; no weights updated",
            "split": "train",
            "training_scene_ids": dataset.scene_ids,
            "training_observation_count": len(dataset),
            "deterministic_dataset_epoch": 0,
            "lr_patch_size": dataset.patch_size_lr,
            "hr_patch_size": int(dataset.patch_size_lr) * 3,
            "discriminator_receptive_field": 2 ** (discriminator.config.num_layers + 2) - 1,
            "output_logits_per_patch": int(logits.numel()) if counts else 0,
            "patches_with_at_least_one_valid_logit": has_logits,
            "patches_without_valid_logit": len(counts) - has_logits,
            "valid_logit_fraction_across_patches": has_logits / len(counts) if counts else 0.0,
            "valid_logits_min": min(counts) if counts else None,
            "valid_logits_mean": sum(counts) / len(counts) if counts else None,
            "valid_logits_max": max(counts) if counts else None,
            "per_scene": {
                scene_id: {
                    "patch_count": len(scene_values),
                    "patches_with_valid_logit": sum(value > 0 for value in scene_values),
                    "mean_valid_logits": sum(scene_values) / len(scene_values),
                }
                for scene_id, scene_values in sorted(scene_counts.items())
            },
            "limitation": "Counts describe one deterministic crop per LR observation at epoch 0; random crops can vary in later epochs.",
        }
        serialized = json.dumps(report, indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.exists():
                raise FileExistsError(f"refusing to overwrite mask preflight report: {args.output}")
            args.output.write_text(serialized, encoding="utf-8")
        print(serialized)
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"GAN mask preflight failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
