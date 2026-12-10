"""API-level integration tests using only local synthetic data."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from satvision_ai.api.app import create_app
from satvision_ai.api.config import Settings
from satvision_ai.api.process_lock import SingleProcessLock
from satvision_ai.api.security import token_digest
from satvision_ai.api.store import JobStore
from satvision_ai.unified_processing import ProcessingResult

from .client import LocalAPIClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def png_bytes(mode: str = "RGB", size: tuple[int, int] = (12, 8)) -> bytes:
    buffer = io.BytesIO()
    if mode == "RGB":
        values = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        values[..., 0] = np.arange(size[0], dtype=np.uint8)[None, :] * 11
        values[..., 1] = 80
        values[..., 2] = 140
        image = Image.fromarray(values)
    else:
        values = np.arange(size[0] * size[1], dtype=np.uint16).reshape(size[1], size[0])
        image = Image.fromarray(values)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def geotiff_bytes() -> bytes:
    buffer = io.BytesIO()
    profile = {
        "driver": "GTiff",
        "width": 9,
        "height": 7,
        "count": 1,
        "dtype": "uint16",
        "crs": "EPSG:32612",
        "transform": Affine(10, 0, 500000, 0, -10, 4100000),
        "nodata": 65535,
    }
    with MemoryFile() as memory:
        with memory.open(**profile) as dataset:
            values = np.arange(63, dtype=np.uint16).reshape(7, 9)
            values[0, 0] = 65535
            dataset.write(values, 1)
            dataset.update_tags(
                SENSOR="Synthetic sensor",
                TIFFTAG_DOCUMENTNAME=r"C:\Users\private\secret.tif",
            )
        buffer.write(memory.read())
    return buffer.getvalue()


@pytest.fixture
def api(tmp_path: Path):
    settings = Settings(project_root=PROJECT_ROOT, data_root=tmp_path / "api-data")
    app = create_app(settings)
    with LocalAPIClient(app) as client:
        yield client, settings


def upload(client: LocalAPIClient, payload: bytes, filename: str = "anything.bin") -> tuple[dict, str]:
    response = client.post(
        "/api/v1/images/upload",
        files={"file": (filename, payload, "application/octet-stream")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body, body["access_token"]


def wait_for_job(client: LocalAPIClient, job_id: str, token: str) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}", headers={"X-Resource-Token": token})
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in {"completed", "failed"}:
            return body
        time.sleep(0.025)
    raise AssertionError("job did not finish within the test timeout")


def test_openapi_system_models_and_docs(api) -> None:
    client, _ = api
    spec = client.get("/api/v1/openapi.json")
    assert spec.status_code == 200
    expected = {
        "/api/v1/health",
        "/api/v1/system",
        "/api/v1/models",
        "/api/v1/images/upload",
        "/api/v1/images/{image_id}",
        "/api/v1/images/{image_id}/preview",
        "/api/v1/enhance",
        "/api/v1/jobs/{job_id}",
        "/api/v1/jobs/{job_id}/download",
        "/api/v1/jobs/{job_id}/preview",
        "/api/v1/history",
    }
    assert expected <= set(spec.json()["paths"])
    assert client.get("/docs").status_code == 200
    assert client.get("/api/v1/health").json()["status"] == "ok"
    system = client.get("/api/v1/system").json()
    assert "cuda_available" in system and "gpu_name" in system
    models = client.get("/api/v1/models").json()["models"]
    assert {model["id"] for model in models} >= {"realesrgan_rgb", "rrdbnet_nir", "bicubic"}
    assert all("path" not in str(model).lower() for model in models)
    cors = client.get("/api/v1/health", headers={"Origin": "https://unapproved.example"})
    assert "access-control-allow-origin" not in cors.headers


def test_upload_sniffs_actual_format_and_scopes_capability(api) -> None:
    client, settings = api
    uploaded, token = upload(client, png_bytes(), "../../fake.tiff")
    image_id = uploaded["image_id"]
    assert uploaded["inspection"]["format"] == "PNG"
    assert uploaded["inspection"]["category"] == "rgb"
    assert "path" not in uploaded["inspection"]
    assert client.get(f"/api/v1/images/{image_id}").status_code == 401
    assert client.get(
        f"/api/v1/images/{image_id}", headers={"X-Resource-Token": "wrong"}
    ).status_code == 404
    detail = client.get(
        f"/api/v1/images/{image_id}", headers={"X-Resource-Token": token}
    )
    assert detail.status_code == 200
    database = settings.database_path.read_bytes()
    assert token.encode() not in database


def test_source_preview_requires_capability_and_leaves_geotiff_unchanged(api) -> None:
    client, settings = api
    source_bytes = geotiff_bytes()
    uploaded, token = upload(client, source_bytes, "source.tif")
    image_id = uploaded["image_id"]

    unauthorized = client.get(
        f"/api/v1/images/{image_id}/preview",
        headers={"X-Resource-Token": "wrong"},
    )
    assert unauthorized.status_code == 404

    preview = client.get(
        f"/api/v1/images/{image_id}/preview",
        headers={"X-Resource-Token": token},
    )
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/jpeg"
    assert preview.headers["x-satvision-preview"].startswith("display-only")
    with Image.open(io.BytesIO(preview.content)) as image:
        assert image.size == (9, 7)
    stored_record = JobStore(settings.database_path).authorized_image(image_id, token)
    assert Path(stored_record["file_path"]).read_bytes() == source_bytes


def test_invalid_and_oversized_uploads_fail_cleanly(tmp_path: Path) -> None:
    settings = Settings(
        project_root=PROJECT_ROOT,
        data_root=tmp_path / "api-data",
        max_upload_bytes=64,
    )
    with LocalAPIClient(create_app(settings)) as client:
        invalid = client.post(
            "/api/v1/images/upload",
            files={"file": ("image.png", b"not an image", "image/png")},
        )
        assert invalid.status_code == 415
        large = client.post(
            "/api/v1/images/upload",
            files={"file": ("image.png", png_bytes(size=(40, 40)), "image/png")},
        )
        assert large.status_code == 413
        body_limited = client.post(
            "/api/v1/images/upload",
            content=b"x" * (settings.max_request_bytes + 1),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert body_limited.status_code == 413
        assert list(settings.staging_root.glob(".upload-*")) == []


def test_output_pixel_and_byte_limits_are_enforced(tmp_path: Path) -> None:
    pixel_settings = Settings(
        project_root=PROJECT_ROOT,
        data_root=tmp_path / "pixel-limit-data",
        max_output_pixels=100,
    )
    with LocalAPIClient(create_app(pixel_settings)) as client:
        uploaded, token = upload(client, png_bytes(size=(12, 8)))
        response = client.post(
            "/api/v1/enhance",
            headers={"X-Resource-Token": token},
            json={
                "image_id": uploaded["image_id"],
                "model": "bicubic",
                "scale": 2,
                "device": "cpu",
            },
        )
        assert response.status_code == 413

    byte_settings = Settings(
        project_root=PROJECT_ROOT,
        data_root=tmp_path / "byte-limit-data",
        max_output_bytes=1,
    )
    with LocalAPIClient(create_app(byte_settings)) as client:
        uploaded, token = upload(client, png_bytes())
        accepted = client.post(
            "/api/v1/enhance",
            headers={"X-Resource-Token": token},
            json={
                "image_id": uploaded["image_id"],
                "model": "bicubic",
                "scale": 2,
                "device": "cpu",
            },
        )
        assert accepted.status_code == 202
        failed = wait_for_job(client, accepted.json()["job_id"], token)
        assert failed["status"] == "failed"
        assert not list(byte_settings.output_root.glob("*"))


def test_bicubic_job_lifecycle_download_preview_history_delete(api) -> None:
    client, settings = api
    uploaded, token = upload(client, png_bytes())
    unauthorized = client.post(
        "/api/v1/enhance",
        json={"image_id": uploaded["image_id"], "model": "bicubic", "scale": 2, "device": "cpu"},
    )
    assert unauthorized.status_code == 401
    accepted = client.post(
        "/api/v1/enhance",
        headers={"X-Resource-Token": token},
        json={
            "image_id": uploaded["image_id"],
            "model": "bicubic",
            "scale": 2,
            "device": "cpu",
        },
    )
    assert accepted.status_code == 202, accepted.text
    job_id = accepted.json()["job_id"]
    job = wait_for_job(client, job_id, token)
    assert job["status"] == "completed", job
    assert job["result"]["selected_model"] == "bicubic"
    assert job["result"]["input_dimensions"] == [12, 8]
    assert job["result"]["output_dimensions"] == [24, 16]
    assert job["result"]["reference_metrics"] is None
    assert "output_path" not in job["result"]
    assert settings.database_path.exists()

    downloaded = client.get(
        f"/api/v1/jobs/{job_id}/download", headers={"X-Resource-Token": token}
    )
    assert downloaded.status_code == 200
    assert downloaded.content.startswith(b"\x89PNG")
    preview = client.get(
        f"/api/v1/jobs/{job_id}/preview", headers={"X-Resource-Token": token}
    )
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/jpeg"
    assert preview.headers["x-satvision-preview"].startswith("display-only")

    history = client.get("/api/v1/history", headers={"X-Resource-Token": token})
    assert history.status_code == 200
    assert history.json()["total"] == 1
    assert "owner_token_hash" not in history.text
    assert client.delete(
        f"/api/v1/jobs/{job_id}", headers={"X-Resource-Token": "wrong"}
    ).status_code == 404
    assert client.delete(
        f"/api/v1/jobs/{job_id}", headers={"X-Resource-Token": token}
    ).status_code == 204
    assert client.get(
        f"/api/v1/jobs/{job_id}", headers={"X-Resource-Token": token}
    ).status_code == 404


def test_geotiff_job_preserves_metadata_and_mask(api) -> None:
    client, _ = api
    uploaded, token = upload(client, geotiff_bytes(), "sample.tif")
    assert uploaded["inspection"]["geographic"]["crs"] == "EPSG:32612"
    assert uploaded["inspection"]["metadata"]["SENSOR"] == "Synthetic sensor"
    assert "TIFFTAG_DOCUMENTNAME" not in uploaded["inspection"]["metadata"]
    accepted = client.post(
        "/api/v1/enhance",
        headers={"X-Resource-Token": token},
        json={
            "image_id": uploaded["image_id"],
            "model": "interpolation",
            "scale": 2,
            "device": "cpu",
        },
    )
    assert accepted.status_code == 202, accepted.text
    job = wait_for_job(client, accepted.json()["job_id"], token)
    assert job["status"] == "completed", job
    response = client.get(
        f"/api/v1/jobs/{job['job_id']}/download", headers={"X-Resource-Token": token}
    )
    assert response.status_code == 200
    with MemoryFile(response.content) as memory, memory.open() as raster:
        assert raster.width == 18 and raster.height == 14
        assert raster.count == 1 and raster.dtypes == ("uint16",)
        assert raster.crs.to_string() == "EPSG:32612"
        assert raster.bounds.left == pytest.approx(500000)
        assert raster.res == pytest.approx((5, 5))
        assert raster.nodata == 65535


def test_reference_metrics_require_an_authorized_shape_matched_reference(api) -> None:
    client, _ = api
    source, source_token = upload(client, png_bytes(size=(6, 4)))
    reference, reference_token = upload(client, png_bytes(size=(12, 8)))
    mismatch, mismatch_token = upload(client, png_bytes(size=(11, 8)))
    payload = {
        "image_id": source["image_id"],
        "reference_image_id": reference["image_id"],
        "confirm_reference_pairing": True,
        "model": "bicubic",
        "scale": 2,
        "device": "cpu",
    }
    headers = {"X-Resource-Token": source_token}
    missing_reference_auth = client.post("/api/v1/enhance", json=payload, headers=headers)
    assert missing_reference_auth.status_code == 401
    wrong_reference_auth = client.post(
        "/api/v1/enhance",
        json=payload,
        headers={**headers, "X-Reference-Token": mismatch_token},
    )
    assert wrong_reference_auth.status_code == 404
    unconfirmed_pairing = client.post(
        "/api/v1/enhance",
        json={**payload, "confirm_reference_pairing": False},
        headers={**headers, "X-Reference-Token": reference_token},
    )
    assert unconfirmed_pairing.status_code == 422
    wrong_shape_payload = {**payload, "reference_image_id": mismatch["image_id"]}
    wrong_shape = client.post(
        "/api/v1/enhance",
        json=wrong_shape_payload,
        headers={**headers, "X-Reference-Token": mismatch_token},
    )
    assert wrong_shape.status_code == 422

    accepted = client.post(
        "/api/v1/enhance",
        json=payload,
        headers={**headers, "X-Reference-Token": reference_token},
    )
    assert accepted.status_code == 202, accepted.text
    job = wait_for_job(client, accepted.json()["job_id"], source_token)
    assert job["status"] == "completed", job
    metrics = job["result"]["reference_metrics"]
    assert metrics is not None
    assert {"psnr_db", "ssim", "mae"} <= set(metrics["pooled"])


def test_unknown_single_channel_cannot_select_nir_ai_without_confirmation(api) -> None:
    client, _ = api
    uploaded, token = upload(client, png_bytes("I;16"))
    result = client.post(
        "/api/v1/enhance",
        headers={"X-Resource-Token": token},
        json={
            "image_id": uploaded["image_id"],
            "model": "rrdbnet_nir",
            "scale": 3,
            "device": "cpu",
        },
    )
    assert result.status_code == 422


def test_restart_recovery_marks_queued_jobs_failed(tmp_path: Path) -> None:
    data_root = tmp_path / "api-data"
    store = JobStore(data_root / "jobs.sqlite3")
    store.initialize()
    image_path = data_root / "uploads" / "image.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(png_bytes())
    owner_hash = token_digest("capability")
    store.create_image("image-id", image_path, {"category": "rgb"}, owner_hash, 1)
    store.create_job(
        "job-id",
        store.get_image("image-id"),
        {"model": "bicubic"},
        data_root / "outputs" / "job.png",
        data_root / "previews" / "job.jpg",
    )
    assert store.recover_unfinished() == 1
    assert store.get_job_internal("job-id")["status"] == "failed"
    assert store.get_job_internal("job-id")["error"] == "job interrupted by server restart"


def test_single_worker_and_bounded_queue(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    active = 0
    peak = 0

    def slow_processor(input_path: Path, output_path: Path, **kwargs) -> ProcessingResult:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        started.set()
        release.wait(timeout=10)
        with Image.open(input_path) as image:
            result_image = image.resize(
                (image.width * kwargs["scale"], image.height * kwargs["scale"]),
                Image.Resampling.BICUBIC,
            )
            result_image.save(output_path)
            output_dimensions = result_image.size
            input_dimensions = image.size
        with lock:
            active -= 1
        return ProcessingResult(
            input_path=str(input_path),
            output_path=str(output_path),
            input_dimensions=input_dimensions,
            output_dimensions=output_dimensions,
            selected_model="bicubic",
            scaling_factor=kwargs["scale"],
            native_ai_scaling=False,
            processing_method="bicubic",
            elapsed_seconds=0.01,
            device="cpu",
            warnings=(),
        )

    settings = Settings(
        project_root=PROJECT_ROOT,
        data_root=tmp_path / "bounded-api-data",
        queue_size=1,
    )
    try:
        with LocalAPIClient(create_app(settings, processor=slow_processor)) as client:
            uploaded, token = upload(client, png_bytes())
            request_json = {
                "image_id": uploaded["image_id"],
                "model": "bicubic",
                "scale": 2,
                "device": "cpu",
            }
            headers = {"X-Resource-Token": token}
            first = client.post("/api/v1/enhance", json=request_json, headers=headers)
            assert first.status_code == 202
            assert started.wait(timeout=5)
            second = client.post("/api/v1/enhance", json=request_json, headers=headers)
            assert second.status_code == 202
            third = client.post("/api/v1/enhance", json=request_json, headers=headers)
            assert third.status_code == 503
            release.set()
            assert wait_for_job(client, first.json()["job_id"], token)["status"] == "completed"
            assert wait_for_job(client, second.json()["job_id"], token)["status"] == "completed"
        assert peak == 1
    finally:
        release.set()


def test_worker_failure_is_sanitized_and_server_recovery_is_visible(tmp_path: Path) -> None:
    settings = Settings(project_root=PROJECT_ROOT, data_root=tmp_path / "restart-api-data")
    token = "known-local-capability"
    image_id = "3fe2b5b4-6f1f-477c-b302-90ee973ad17d"
    job_id = "5e383be5-2f47-4aaf-8ec9-4638de5f13ac"
    store = JobStore(settings.database_path)
    store.initialize()
    image_path = settings.upload_root / f"{image_id}.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(png_bytes())
    image = {
        "image_id": image_id,
        "token_hash": token_digest(token),
    }
    store.create_image(
        image_id,
        image_path,
        {"format": "PNG", "width": 12, "height": 8, "channel_count": 3},
        image["token_hash"],
        image_path.stat().st_size,
    )
    output_path = settings.output_root / f"{job_id}.png"
    preview_path = settings.preview_root / f"{job_id}.jpg"
    output_path.parent.mkdir(parents=True)
    output_path.write_bytes(b"partial output")
    preview_path.parent.mkdir(parents=True)
    preview_path.write_bytes(b"partial preview")
    store.create_job(job_id, image, {"model": "bicubic"}, output_path, preview_path)

    with LocalAPIClient(create_app(settings)) as client:
        response = client.get(
            f"/api/v1/jobs/{job_id}", headers={"X-Resource-Token": token}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "failed"
        assert response.json()["error"] == "job interrupted by server restart"
        assert not output_path.exists() and not preview_path.exists()

    def failing_processor(input_path: Path, output_path: Path, **kwargs) -> ProcessingResult:
        raise RuntimeError(f"private machine path: {output_path}")

    failure_settings = Settings(
        project_root=PROJECT_ROOT,
        data_root=tmp_path / "failure-api-data",
    )
    with LocalAPIClient(create_app(failure_settings, processor=failing_processor)) as client:
        uploaded, upload_token = upload(client, png_bytes())
        accepted = client.post(
            "/api/v1/enhance",
            headers={"X-Resource-Token": upload_token},
            json={
                "image_id": uploaded["image_id"],
                "model": "bicubic",
                "scale": 2,
                "device": "cpu",
            },
        )
        assert accepted.status_code == 202
        failed = wait_for_job(client, accepted.json()["job_id"], upload_token)
        assert failed["status"] == "failed"
        assert "private machine path" not in str(failed)
        assert str(failure_settings.data_root) not in str(failed)


def test_local_api_process_lock_prevents_second_worker(tmp_path: Path) -> None:
    path = tmp_path / "api-process.lock"
    first = SingleProcessLock(path)
    second = SingleProcessLock(path)
    first.acquire()
    try:
        with pytest.raises(RuntimeError, match="another SatVision API process"):
            second.acquire()
    finally:
        first.release()
