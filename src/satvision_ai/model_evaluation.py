"""Learned-model evaluation using Task 004's exact NIR metric/mask protocol."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from satvision_ai.evaluation import read_png, select_lr
from satvision_ai.interpolation import nearest_upsample_mask
from satvision_ai.metrics import masked_metrics
from satvision_ai.normalization import UINT16_MAX, denormalize_tensor, normalize_dn
from satvision_ai.probav import Scene, inspect_scene


@torch.inference_mode()
def predict_model_scene(
    model: torch.nn.Module,
    scene: Scene,
    data_range: float = UINT16_MAX,
    normalization_scale: float = UINT16_MAX,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Return one model prediction and shared Task 004 source arrays and masks.

    Predictions are inverse-normalized without clipping. If the model emits
    valid-pixel values outside the declared metric interval, evaluation will
    fail rather than silently clipping those predictions.
    """
    issues = inspect_scene(scene)
    if issues:
        raise ValueError(f"invalid scene {scene.scene_id}: {'; '.join(issues)}")
    if scene.hr is None or scene.hr_mask is None:
        raise ValueError(f"scene {scene.scene_id} has no HR reference or mask")
    frame = select_lr(scene)
    lr = read_png(frame)
    hr = read_png(scene.hr)
    lr_mask = read_png(scene.lr_mask(frame))
    hr_mask = read_png(scene.hr_mask)
    if hr.shape != (lr.shape[0] * 3, lr.shape[1] * 3):
        raise ValueError(f"scene {scene.scene_id} does not have the nominal 3x grid relation")
    if not np.isfinite(lr).all() or not np.isfinite(hr).all():
        raise ValueError(f"scene {scene.scene_id} contains non-finite source values")
    if (lr < 0).any() or (hr < 0).any() or (lr > data_range).any() or (hr > data_range).any():
        raise ValueError(f"scene {scene.scene_id} source values exceed [0, {data_range}]")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    model.to(device)
    was_training = model.training
    model.eval()
    try:
        input_tensor = torch.from_numpy(normalize_dn(lr, normalization_scale)[None, None]).to(device)
        normalized_prediction = model(input_tensor)
    finally:
        model.train(was_training)
    expected_shape = (1, 1, hr.shape[0], hr.shape[1])
    if tuple(normalized_prediction.shape) != expected_shape:
        raise ValueError(
            f"model output must have shape {expected_shape}, got {tuple(normalized_prediction.shape)}"
        )
    prediction_dn = denormalize_tensor(normalized_prediction[0, 0], normalization_scale)
    prediction = prediction_dn.detach().cpu().numpy()

    # Identical to Task 004: best-clear LR frame and HR-SM & projected LR-QM.
    valid = (hr_mask == 1) & nearest_upsample_mask(lr_mask, hr.shape)
    if not np.isfinite(prediction[valid]).all():
        raise ValueError(f"model prediction has non-finite values on valid pixels in {scene.scene_id}")
    return {
        "scene_id": scene.scene_id,
        "lr_frame": frame.name,
        "lr": lr,
        "hr": hr,
        "prediction": prediction,
        "lr_mask": lr_mask == 1,
        "hr_mask": hr_mask == 1,
        "projected_lr_mask": nearest_upsample_mask(lr_mask, hr.shape),
        "valid_mask": valid,
        "data_range": data_range,
        "normalization_scale": normalization_scale,
    }


def evaluate_model_scene(
    model: torch.nn.Module,
    scene: Scene,
    data_range: float = UINT16_MAX,
    normalization_scale: float = UINT16_MAX,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate one model with Task 004 frame selection, mask and metric protocol."""
    arrays = predict_model_scene(model, scene, data_range, normalization_scale, device)
    prediction = arrays["prediction"]
    hr = arrays["hr"]
    valid = arrays["valid_mask"]
    metrics = masked_metrics(
        prediction, hr, valid, data_range, allow_prediction_outside_range=True
    )
    difference = prediction[valid].astype(np.float64) - hr[valid].astype(np.float64)
    mse = float(np.mean(np.square(difference)))
    return {
        "scene_id": arrays["scene_id"],
        "lr_frame": arrays["lr_frame"],
        **asdict(metrics),
        "valid_pixel_percent": 100.0 * metrics.valid_pixels / int(hr.size),
        "total_hr_pixels": int(hr.size),
        "mse": mse,
        "data_range": data_range,
        "normalization_scale": normalization_scale,
        "metric_protocol": "Task 004 masked PSNR/SSIM/MAE; no prediction clipping",
    }
