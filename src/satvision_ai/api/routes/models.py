"""Public model capability catalogue; local file paths stay private."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from satvision_ai.api.dependencies import Services, get_services

router = APIRouter(tags=["models"])

_MODEL_INFO = (
    {
        "id": "auto",
        "label": "Automatic safe routing",
        "categories": ["rgb", "nir", "grayscale", "multispectral"],
        "scales": [2, 3, 4],
        "native_ai_scales": [],
        "limitations": ["Routing uses image metadata and explicit NIR confirmation."],
    },
    {
        "id": "realesrgan_rgb",
        "label": "Real-ESRGAN RGB x4",
        "categories": ["rgb"],
        "scales": [4],
        "native_ai_scales": [4],
        "limitations": ["Display-oriented RGB model; output is not scientific ground truth."],
    },
    {
        "id": "rrdbnet_nir",
        "label": "RRDBNet verified NIR x3",
        "categories": ["verified_nir"],
        "scales": [3],
        "native_ai_scales": [3],
        "limitations": ["Single-channel input requires NIR metadata or explicit confirmation."],
    },
    {
        "id": "esrgan_nir",
        "label": "ESRGAN-inspired verified NIR x3",
        "categories": ["verified_nir"],
        "scales": [3],
        "native_ai_scales": [3],
        "limitations": ["NIR evaluation regressed on some baseline metrics; use cautiously."],
    },
    {
        "id": "bicubic",
        "label": "Bicubic interpolation",
        "categories": ["rgb", "nir", "grayscale"],
        "scales": [2, 3, 4],
        "native_ai_scales": [],
        "limitations": ["Interpolation only; not AI enhancement."],
    },
    {
        "id": "interpolation",
        "label": "Safe per-band interpolation",
        "categories": ["rgb", "nir", "grayscale", "multispectral"],
        "scales": [2, 3, 4],
        "native_ai_scales": [],
        "limitations": ["Interpolation only; not AI enhancement."],
    },
)


@router.get("/models")
def models(
    services: Annotated[Services, Depends(get_services)],
) -> dict[str, list[dict[str, object]]]:
    result = []
    for model in _MODEL_INFO:
        model_id = str(model["id"])
        available = model_id in {"auto", "bicubic", "interpolation"} or services.registry.available(
            model_id
        )
        result.append({**model, "available": available})
    return {"models": result}
