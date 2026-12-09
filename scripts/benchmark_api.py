"""Exercise the running local API on existing RGB, PROBA-V NIR and GeoTIFF samples."""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from rasterio.io import MemoryFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    {
        "id": "sentinel2_rgb_realesrgan_x4",
        "source": Path("data/external/task006c/sentinel2_oresund_2019-01-02.jpg"),
        "model": "realesrgan_rgb",
        "scale": 4,
        "device": "auto",
        "confirm_nir": False,
        "provenance": "Existing Task 006C Sentinel-2 RGB evaluation sample; inference demonstration only.",
    },
    {
        "id": "probav_nir_rrdbnet_x3",
        "source": Path("data/processed/probav_nir_12/train/NIR/imgset0619/LR000.png"),
        "model": "rrdbnet_nir",
        "scale": 3,
        "device": "auto",
        "confirm_nir": True,
        "provenance": "Existing official PROBA-V prepared NIR training scene; explicitly confirmed as NIR.",
    },
    {
        "id": "usgs_3dep_geotiff_bicubic_x2",
        "source": Path("data/external/task006d/meteor-crater-arizona-2m-lidar-dem-sample.tif"),
        "model": "bicubic",
        "scale": 2,
        "device": "cpu",
        "confirm_nir": False,
        "provenance": "Public-domain USGS 3DEP lidar-derived DEM sample; geospatial I/O demonstration, not satellite imagery.",
    },
)


def run_scenario(client: httpx.Client, base_url: str, scenario: dict[str, Any]) -> dict[str, Any]:
    source: Path = PROJECT_ROOT / scenario["source"]
    if not source.is_file():
        raise FileNotFoundError(f"required local sample is missing: {scenario['source']}")
    content_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
    started = time.perf_counter()
    with source.open("rb") as stream:
        uploaded_response = client.post(
            f"{base_url}/api/v1/images/upload",
            files={"file": (source.name, stream, content_type)},
        )
    upload_seconds = time.perf_counter() - started
    uploaded_response.raise_for_status()
    uploaded = uploaded_response.json()
    token = uploaded["access_token"]
    headers = {"X-Resource-Token": token}

    submitted_at = time.perf_counter()
    submitted = client.post(
        f"{base_url}/api/v1/enhance",
        headers=headers,
        json={
            "image_id": uploaded["image_id"],
            "model": scenario["model"],
            "scale": scenario["scale"],
            "device": scenario["device"],
            "confirm_nir": scenario["confirm_nir"],
        },
    )
    submitted.raise_for_status()
    job_id = submitted.json()["job_id"]
    queue_wait_started = time.perf_counter()
    while time.perf_counter() - queue_wait_started < 1800:
        job_response = client.get(f"{base_url}/api/v1/jobs/{job_id}", headers=headers)
        job_response.raise_for_status()
        job = job_response.json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.25)
    else:
        raise TimeoutError(f"API job did not finish: {scenario['id']}")
    total_seconds = time.perf_counter() - submitted_at
    if job["status"] != "completed":
        raise RuntimeError(f"API processing failed for {scenario['id']}: {job.get('error')}")

    download = client.get(f"{base_url}/api/v1/jobs/{job_id}/download", headers=headers)
    preview = client.get(f"{base_url}/api/v1/jobs/{job_id}/preview", headers=headers)
    download.raise_for_status()
    preview.raise_for_status()
    result = job["result"]
    if source.suffix.lower() in {".tif", ".tiff"}:
        with MemoryFile(download.content) as memory, memory.open() as raster:
            output_verification = {
                "format": "GeoTIFF",
                "width": raster.width,
                "height": raster.height,
                "count": raster.count,
                "dtype": list(raster.dtypes),
                "crs": raster.crs.to_string() if raster.crs else None,
                "bounds": list(raster.bounds),
                "resolution": list(raster.res),
                "nodata": list(raster.nodatavals),
            }
    else:
        with Image.open(io.BytesIO(download.content)) as decoded:
            output_verification = {
                "format": decoded.format,
                "width": decoded.width,
                "height": decoded.height,
                "mode": decoded.mode,
                "dtype": str(np.asarray(decoded).dtype),
            }
    return {
        "scenario": scenario["id"],
        "source_name": source.name,
        "provenance": scenario["provenance"],
        "input_inspection": uploaded["inspection"],
        "job_id": job_id,
        "status": job["status"],
        "model": result["selected_model"],
        "processing_method": result["processing_method"],
        "native_ai_scaling": result["native_ai_scaling"],
        "scale": result["scaling_factor"],
        "input_dimensions": result["input_dimensions"],
        "output_dimensions": result["output_dimensions"],
        "device": result["device"],
        "upload_seconds": upload_seconds,
        "engine_seconds": result["elapsed_seconds"],
        "submit_to_complete_seconds": total_seconds,
        "download_bytes": len(download.content),
        "output_verification": output_verification,
        "preview_bytes": len(preview.content),
        "preview_content_type": preview.headers.get("content-type"),
        "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": result["peak_cuda_reserved_bytes"],
        "oom_retries": result["oom_retries"],
        "reference_metrics": result["reference_metrics"],
        "warnings": result["warnings"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports/generated/task007_api_benchmark.json",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=10.0)) as client:
        health = client.get(f"{base_url}/api/v1/health")
        health.raise_for_status()
        system = client.get(f"{base_url}/api/v1/system")
        system.raise_for_status()
        docs = client.get(f"{base_url}/docs")
        openapi = client.get(f"{base_url}/api/v1/openapi.json")
        docs.raise_for_status()
        openapi.raise_for_status()
        path_count = len(openapi.json().get("paths", {}))
        results = [run_scenario(client, base_url, scenario) for scenario in SCENARIOS]

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "swagger_ui_http_status": docs.status_code,
        "openapi_http_status": openapi.status_code,
        "openapi_path_count": path_count,
        "system": system.json(),
        "results": results,
        "notes": [
            "This is a local API integration/performance demonstration, not a quality evaluation.",
            "No reference images were supplied, so no PSNR, SSIM or MAE was computed.",
            "The GeoTIFF sample is a public-domain lidar DEM, not optical satellite imagery.",
            "The NIR source is explicitly identified by the operator; single-band shape is not treated as proof of NIR.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
