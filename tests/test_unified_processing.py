from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, PngImagePlugin
from torch.nn import functional as F

from satvision_ai.image_inspection import (
    ImageInspection,
    inspect_image,
    read_image,
)
from satvision_ai.unified_processing import (
    ModelRegistry,
    ModelRoute,
    process_array_tiled,
    process_image,
    route_model,
)


class AvailableRegistry(ModelRegistry):
    def __init__(self, available: set[str] | None = None, model: torch.nn.Module | None = None):
        super().__init__(project_root=Path.cwd())
        self.available_names = available or set()
        self.test_model = model

    def available(self, model_name: str) -> bool:
        return model_name in self.available_names

    def get(self, model_name: str) -> torch.nn.Module:
        if self.test_model is None:
            raise AssertionError(f"unexpected learned model load: {model_name}")
        return self.test_model


class ThreeXIdentity(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.interpolate(value, scale_factor=3, mode="nearest")


class FourXIdentity(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.interpolate(value, scale_factor=4, mode="nearest")


class SimulatedCudaOom(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated CUDA out of memory for recovery test")
        return F.interpolate(value, scale_factor=3, mode="nearest")


def _inspection(
    *,
    category: str,
    channels: int,
    dtype: str,
    spectral: str | None = None,
    image_format: str = "TIFF",
) -> ImageInspection:
    return ImageInspection(
        path="memory",
        format=image_format,
        width=16,
        height=16,
        channel_count=channels,
        dtype=dtype,
        bit_depth_per_channel=(np.dtype(dtype).itemsize * 8,) * channels,
        category=category,
        spectral_bands=(spectral,) if channels == 1 else (None,) * channels,
        spectral_band=spectral,
        geographic=None,  # type: ignore[arg-type]
        nodata_values=(None,) * channels,
        valid_pixel_percent=100.0,
        metadata={},
    )


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    *,
    crs: str = "EPSG:32610",
    transform=None,
    nodata=None,
    valid_mask: np.ndarray | None = None,
    descriptions: tuple[str, ...] | None = None,
    tags: dict[str, str] | None = None,
    colorinterp=None,
) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import Affine

    bands = np.asarray(data)
    if bands.ndim != 3:
        raise ValueError("fixture band data must have shape [C,H,W]")
    count, height, width = bands.shape
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": count,
        "dtype": str(bands.dtype),
        "crs": crs,
        "transform": transform or Affine(10, 0, 500000, 0, -10, 4100000),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
        path, "w", **profile
    ) as dataset:
        dataset.write(bands)
        if valid_mask is not None:
            dataset.write_mask(np.asarray(valid_mask, dtype=np.uint8) * 255)
        if descriptions:
            for index, description in enumerate(descriptions, start=1):
                dataset.set_band_description(index, description)
        if tags:
            dataset.update_tags(**tags)
        if colorinterp:
            dataset.colorinterp = colorinterp


def test_inspection_distinguishes_rgb_gray_and_16bit_png(tmp_path: Path) -> None:
    rgb_path = tmp_path / "display.png"
    Image.fromarray(np.zeros((11, 13, 3), dtype=np.uint8)).save(rgb_path)
    rgb = inspect_image(rgb_path)
    assert (rgb.width, rgb.height, rgb.channel_count, rgb.dtype) == (13, 11, 3, "uint8")
    assert rgb.category == "rgb"

    gray_path = tmp_path / "gray.png"
    Image.fromarray(np.arange(143, dtype=np.uint8).reshape(11, 13)).save(gray_path)
    gray = inspect_image(gray_path)
    assert gray.category == "grayscale"
    assert gray.spectral_band is None

    scientific_path = tmp_path / "science.png"
    values = np.arange(143, dtype=np.uint16).reshape(11, 13) * 300
    Image.fromarray(values).save(scientific_path)
    scientific = inspect_image(scientific_path)
    assert scientific.dtype == "uint16"
    assert scientific.bit_depth_per_channel == (16,)
    assert read_image(scientific_path, inspection=scientific).data.dtype == np.uint16


def test_inspection_accepts_explicit_png_nir_metadata(tmp_path: Path) -> None:
    path = tmp_path / "nir.png"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("spectral_band", "NIR")
    Image.fromarray(np.zeros((12, 12), dtype=np.uint16)).save(path, pnginfo=metadata)
    inspection = inspect_image(path)
    assert inspection.is_verified_nir
    assert inspection.category == "nir"


def test_alpha_is_inspected_as_validity_and_preserved_in_png(tmp_path: Path) -> None:
    source = tmp_path / "rgba.png"
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[..., :3] = 100
    pixels[0, 0, 3] = 0
    pixels[0, 1, 3] = 128
    pixels[1:, :, 3] = 255
    Image.fromarray(pixels).save(source)
    info = inspect_image(source)
    assert info.category == "rgb"
    assert info.valid_pixel_percent < 100
    decoded = read_image(source, inspection=info)
    assert decoded.data.shape == (8, 8, 3)
    assert decoded.alpha is not None and decoded.alpha[0, 1] == 128

    output = tmp_path / "rgba_upscaled.png"
    result = process_image(source, output, scale=2, model="bicubic", tile_size=8, halo=2)
    assert result.output_dimensions == (16, 16)
    with Image.open(output) as saved:
        alpha = np.asarray(saved.getchannel("A"))
    assert set(np.unique(alpha)) == {0, 128, 255}


def test_palette_transparency_contributes_to_valid_coverage(tmp_path: Path) -> None:
    path = tmp_path / "palette.png"
    image = Image.fromarray(np.array([[0, 1], [1, 0]], dtype=np.uint8))
    image.putpalette([255, 0, 0, 0, 255, 0] + [0] * (768 - 6))
    image.info["transparency"] = 0
    image.save(path)
    inspection = inspect_image(path)
    assert inspection.category == "rgb"
    assert inspection.channel_count == 4
    assert inspection.valid_pixel_percent == 50.0


def test_inspection_rejects_malformed_oversize_and_unsupported_files(tmp_path: Path) -> None:
    malformed = tmp_path / "broken.png"
    malformed.write_bytes(b"not a png")
    with pytest.raises(ValueError, match="malformed PNG header"):
        inspect_image(malformed)

    valid = tmp_path / "valid.png"
    Image.fromarray(np.zeros((10, 10), dtype=np.uint8)).save(valid)
    with pytest.raises(ValueError, match="configured.*limit"):
        inspect_image(valid, max_pixels=50)
    unsupported = tmp_path / "image.bmp"
    unsupported.write_bytes(b"anything")
    with pytest.raises(ValueError, match="unsupported image extension"):
        inspect_image(unsupported)


def test_unknown_gray_routes_to_interpolation_and_not_nir() -> None:
    gray = _inspection(category="grayscale", channels=1, dtype="uint16")
    route = route_model(gray, scale=3, registry=AvailableRegistry({"rrdbnet_nir"}))
    assert route.model == "bicubic"
    assert route.native_ai is False
    assert "not assumed to be NIR" in route.warnings[0]

    with pytest.raises(ValueError, match="explicit NIR metadata or confirm_nir"):
        route_model(gray, scale=3, model="rrdbnet_nir", registry=AvailableRegistry({"rrdbnet_nir"}))


def test_explicit_nir_confirmation_and_metadata_route_only_native_x3() -> None:
    gray = _inspection(category="grayscale", channels=1, dtype="uint16")
    registry = AvailableRegistry({"rrdbnet_nir"})
    route = route_model(gray, scale=3, confirm_nir=True, registry=registry)
    assert route.model == "rrdbnet_nir"
    assert route.native_ai
    fallback = route_model(gray, scale=4, confirm_nir=True, registry=registry)
    assert fallback.model == "interpolation"
    with pytest.raises(ValueError, match="native x3"):
        route_model(gray, scale=4, model="rrdbnet_nir", confirm_nir=True, registry=registry)

    nir = _inspection(category="nir", channels=1, dtype="uint16", spectral="NIR")
    assert route_model(nir, scale=3, registry=registry).model == "rrdbnet_nir"


def test_rgb_routing_respects_real_esrgan_native_scale() -> None:
    rgb = _inspection(category="rgb", channels=3, dtype="uint8", image_format="PNG")
    registry = AvailableRegistry({"realesrgan_rgb"})
    assert route_model(rgb, scale=4, registry=registry).model == "realesrgan_rgb"
    route = route_model(rgb, scale=3, registry=registry)
    assert route.model == "bicubic"
    assert not route.native_ai


def test_multispectral_routing_is_per_band_safe_interpolation() -> None:
    multi = _inspection(category="multispectral", channels=5, dtype="uint16")
    route = route_model(multi, scale=2, registry=AvailableRegistry({"rrdbnet_nir", "realesrgan_rgb"}))
    assert route.model == "interpolation"
    assert route.method == "bilinear"
    assert route.native_ai is False


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_tiled_interpolation_preserves_uint16_range_and_dimensions(scale: int) -> None:
    yy, xx = np.mgrid[:25, :29]
    image = ((xx * 1100 + yy * 1300) % 65536).astype(np.uint16)[..., None]
    valid = np.ones(image.shape[:2], dtype=bool)
    route = ModelRoute("interpolation", "multispectral", scale, False, "bilinear")
    output, stats = process_array_tiled(
        image,
        valid,
        route=route,
        tile_size=9,
        halo=3,
    )
    assert output.data.shape == (25 * scale, 29 * scale, 1)
    assert output.data.dtype == np.uint16
    assert output.data.min() >= 0 and output.data.max() <= 65535
    assert output.valid_mask.all()
    assert stats["device"] == "cpu"


def test_tiled_interpolation_keeps_invalid_mask_and_ignores_nodata_value() -> None:
    image = np.full((20, 20, 1), 100, dtype=np.uint16)
    image[:, 10:] = 65535
    valid = np.ones((20, 20), dtype=bool)
    valid[:, 10:] = False
    route = ModelRoute("interpolation", "multispectral", 2, False, "bilinear")
    output, _ = process_array_tiled(image, valid, route=route, tile_size=8, halo=3)
    assert output.valid_mask.shape == (40, 40)
    assert not output.valid_mask[:, 20:].any()
    assert np.all(output.data[output.valid_mask] == 100)


def test_halo_core_assembly_has_no_interpolation_or_ai_tile_seams() -> None:
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, size=(23, 27, 3), dtype=np.uint8)
    valid = np.ones(image.shape[:2], dtype=bool)
    interpolation_route = ModelRoute("bicubic", "rgb", 4, False, "bicubic")
    tiled, _ = process_array_tiled(
        image,
        valid,
        route=interpolation_route,
        tile_size=9,
        halo=3,
    )
    whole, _ = process_array_tiled(
        image,
        valid,
        route=interpolation_route,
        tile_size=64,
        halo=3,
    )
    assert np.array_equal(tiled.data, whole.data)

    ai_route = ModelRoute("realesrgan_rgb", "rgb", 4, True, "ai")
    ai_tiled, _ = process_array_tiled(
        image,
        valid,
        route=ai_route,
        registry=AvailableRegistry({"realesrgan_rgb"}, FourXIdentity()),
        device="cpu",
        tile_size=9,
        halo=34,
    )
    ai_whole, _ = process_array_tiled(
        image,
        valid,
        route=ai_route,
        registry=AvailableRegistry({"realesrgan_rgb"}, FourXIdentity()),
        device="cpu",
        tile_size=64,
        halo=34,
    )
    assert np.array_equal(ai_tiled.data, ai_whole.data)


def test_nir_model_path_checks_shapes_and_preserves_uint16_storage() -> None:
    image = np.arange(16 * 17, dtype=np.uint16).reshape(16, 17, 1) * 180
    valid = np.ones((16, 17), dtype=bool)
    route = ModelRoute("rrdbnet_nir", "nir", 3, True, "ai")
    output, _ = process_array_tiled(
        image,
        valid,
        route=route,
        registry=AvailableRegistry({"rrdbnet_nir"}, ThreeXIdentity()),
        device="cpu",
        tile_size=7,
        halo=2,
    )
    assert output.data.shape == (48, 51, 1)
    assert output.data.dtype == np.uint16
    assert np.isfinite(output.data).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA OOM recovery requires a CUDA-capable test device")
def test_cuda_oom_retries_on_cpu_and_returns_a_complete_output() -> None:
    image = np.arange(8 * 9, dtype=np.uint16).reshape(8, 9, 1) * 100
    valid = np.ones(image.shape[:2], dtype=bool)
    route = ModelRoute("rrdbnet_nir", "nir", 3, True, "ai")
    output, stats = process_array_tiled(
        image,
        valid,
        route=route,
        registry=AvailableRegistry({"rrdbnet_nir"}, SimulatedCudaOom()),
        device="cuda",
        tile_size=16,
        halo=2,
    )
    assert output.data.shape == (24, 27, 1)
    assert output.data.dtype == np.uint16
    assert stats["device"] == "cpu"
    assert stats["oom_retries"] == 1
    assert any("recovered on CPU" in warning for warning in stats["warnings"])


def test_process_image_writes_16bit_png_and_metrics_only_with_reference(tmp_path: Path) -> None:
    source = tmp_path / "input.png"
    reference = tmp_path / "reference.png"
    output = tmp_path / "output.png"
    values = np.arange(64, dtype=np.uint16).reshape(8, 8) * 700
    Image.fromarray(values).save(source)
    expected = np.asarray(Image.fromarray(values).resize((16, 16), Image.Resampling.BICUBIC))
    Image.fromarray(expected.astype(np.uint16)).save(reference)

    result = process_image(source, output, scale=2, device="cpu", tile_size=6, halo=2)
    assert result.reference_metrics is None
    assert result.processing_method == "bicubic"
    assert result.output_dimensions == (16, 16)
    with Image.open(output) as saved:
        assert saved.mode in {"I;16", "I"}
        assert np.asarray(saved).max() > 255

    compared = tmp_path / "compared.png"
    metrics_result = process_image(
        source,
        compared,
        scale=2,
        device="cpu",
        tile_size=8,
        halo=2,
        reference_path=reference,
        reference_data_range=65535,
    )
    assert metrics_result.reference_metrics is not None
    assert set(metrics_result.reference_metrics["pooled"]) == {"psnr_db", "ssim", "mae"}
    assert metrics_result.reference_metrics["data_range"] == 65535


def test_process_image_refuses_overwrite_and_reference_shape_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "in.png"
    output = tmp_path / "out.png"
    reference = tmp_path / "ref.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(source)
    Image.fromarray(np.zeros((9, 9), dtype=np.uint8)).save(reference)
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        process_image(source, output, scale=2)

    with pytest.raises(ValueError, match="do not match prediction"):
        process_image(
            source,
            tmp_path / "mismatch.png",
            scale=2,
            reference_path=reference,
        )


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_geotiff_uint8_grayscale_preserves_grid_mask_nodata_and_metadata(
    tmp_path: Path, scale: int
) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.enums import ColorInterp

    data = np.arange(15 * 17, dtype=np.uint8).reshape(1, 15, 17)
    valid = np.ones(data.shape[1:], dtype=bool)
    valid[:, 8] = False
    data[0, :, 8] = 0
    source = tmp_path / "gray_source.tif"
    output = tmp_path / f"gray_x{scale}.tif"
    _write_geotiff(
        source,
        data,
        nodata=0,
        valid_mask=valid,
        descriptions=("gray",),
        tags={"fixture_source": "synthetic Task 006D test"},
        colorinterp=(ColorInterp.gray,),
    )
    result = process_image(source, output, scale=scale, model="bicubic", tile_size=6, halo=2)
    assert result.selected_model == "bicubic"
    assert result.output_dimensions == (17 * scale, 15 * scale)

    with rasterio.open(source) as before, rasterio.open(output) as after:
        assert after.count == before.count == 1
        assert after.dtypes == before.dtypes == ("uint8",)
        assert after.nodata == before.nodata == 0
        assert after.crs == before.crs
        assert after.bounds == pytest.approx(before.bounds)
        assert after.transform == before.transform @ rasterio.Affine.scale(1 / scale, 1 / scale)
        assert after.descriptions == before.descriptions == ("gray",)
        assert after.tags()["fixture_source"] == "synthetic Task 006D test"
        expected_mask = np.repeat(np.repeat(before.dataset_mask() > 0, scale, axis=0), scale, axis=1)
        assert np.array_equal(after.dataset_mask() > 0, expected_mask)
        assert after.colorinterp == before.colorinterp


def test_geotiff_verified_nir_uint16_uses_native_rrdb_and_keeps_full_uint16_range(
    tmp_path: Path,
) -> None:
    rasterio = pytest.importorskip("rasterio")
    data = np.arange(12 * 14, dtype=np.uint16).reshape(1, 12, 14) * 250
    data[0, 5, 6] = 20000
    valid = np.ones(data.shape[1:], dtype=bool)
    valid[4:6, 6] = False
    data[0, 4:6, 6] = 65535
    source = tmp_path / "nir_source.tif"
    output = tmp_path / "nir_x3.tif"
    _write_geotiff(
        source,
        data,
        nodata=65535,
        valid_mask=valid,
        descriptions=("NIR",),
        tags={"spectral_band": "NIR"},
    )
    inspection = inspect_image(source)
    assert inspection.category == "nir"
    assert inspection.spectral_band == "NIR"
    registry = AvailableRegistry({"rrdbnet_nir"}, ThreeXIdentity())
    result = process_image(source, output, scale=3, registry=registry, device="cpu", tile_size=5, halo=2)
    assert result.selected_model == "rrdbnet_nir"
    assert result.native_ai_scaling
    with rasterio.open(source) as before, rasterio.open(output) as after:
        assert after.dtypes == before.dtypes == ("uint16",)
        assert after.nodata == 65535
        assert after.crs == before.crs
        assert after.bounds == pytest.approx(before.bounds)
        assert after.transform == before.transform @ rasterio.Affine.scale(1 / 3, 1 / 3)
        assert after.descriptions == ("NIR",)
        output_data = after.read(1)
        assert output_data.max() >= 20000
        assert after.dataset_mask().min() == 0


def test_geotiff_rgb_routes_rgb_and_preserves_band_order_and_colorinterp(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.enums import ColorInterp

    data = np.stack(
        [
            np.full((12, 13), 31, dtype=np.uint8),
            np.full((12, 13), 97, dtype=np.uint8),
            np.full((12, 13), 203, dtype=np.uint8),
        ]
    )
    colors = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    source = tmp_path / "rgb_source.tif"
    output = tmp_path / "rgb_x4.tif"
    _write_geotiff(
        source,
        data,
        descriptions=("red", "green", "blue"),
        colorinterp=colors,
    )
    registry = AvailableRegistry({"realesrgan_rgb"}, FourXIdentity())
    result = process_image(source, output, scale=4, registry=registry, device="cpu", tile_size=6, halo=34)
    assert result.selected_model == "realesrgan_rgb"
    with rasterio.open(output) as after:
        assert after.count == 3
        assert after.dtypes == ("uint8",) * 3
        assert after.colorinterp == colors
        output_data = after.read()
        assert tuple(int(output_data[i, 0, 0]) for i in range(3)) == (31, 97, 203)


def test_geotiff_multispectral_uint16_uses_independent_interpolation(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    data = np.stack([np.full((11, 12), 1000 * band, dtype=np.uint16) for band in range(1, 6)])
    source = tmp_path / "multi_source.tif"
    output = tmp_path / "multi_x2.tif"
    descriptions = ("B02", "B03", "B04", "B08", "B11")
    _write_geotiff(source, data, nodata=65535, descriptions=descriptions)
    registry = AvailableRegistry({"rrdbnet_nir", "esrgan_nir", "realesrgan_rgb"}, FourXIdentity())
    result = process_image(source, output, scale=2, registry=registry, device="cpu", tile_size=5, halo=2)
    assert result.selected_model == "interpolation"
    assert result.processing_method == "bilinear"
    assert any("No AI model is validated" in warning for warning in result.warnings)
    with rasterio.open(source) as before, rasterio.open(output) as after:
        assert after.count == before.count == 5
        assert after.dtypes == before.dtypes == ("uint16",) * 5
        assert after.descriptions == descriptions
        assert after.nodata == 65535
        for band, value in enumerate((1000, 2000, 3000, 4000, 5000), start=1):
            assert np.all(after.read(band) == value)

    with pytest.raises(ValueError, match="explicit NIR metadata or confirm_nir"):
        process_image(
            source,
            tmp_path / "bad_nir_route.tif",
            scale=3,
            model="rrdbnet_nir",
            registry=registry,
        )


def test_geotiff_float32_nodata_and_metadata_survive_bicubic_x4(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    data = np.full((1, 10, 12), 248.375, dtype=np.float32)
    valid = np.ones(data.shape[1:], dtype=bool)
    valid[3:5, 4:6] = False
    data[0, ~valid] = -9999.0
    source = tmp_path / "float_dem.tif"
    output = tmp_path / "float_dem_x4.tif"
    _write_geotiff(
        source,
        data,
        nodata=-9999.0,
        valid_mask=valid,
        descriptions=("elevation_m",),
        tags={"units": "metre", "fixture_kind": "float32"},
    )
    result = process_image(source, output, scale=4, model="bicubic", tile_size=5, halo=2)
    assert result.processing_method == "bicubic"
    with rasterio.open(source) as before, rasterio.open(output) as after:
        assert after.dtypes == ("float32",)
        assert after.nodata == -9999.0
        assert after.descriptions == ("elevation_m",)
        assert after.tags()["units"] == "metre"
        assert after.bounds == pytest.approx(before.bounds)
        assert after.transform == before.transform @ rasterio.Affine.scale(0.25, 0.25)
        expected_mask = np.repeat(np.repeat(before.dataset_mask() > 0, 4, axis=0), 4, axis=1)
        assert np.array_equal(after.dataset_mask() > 0, expected_mask)
        assert np.all(after.read(1)[after.dataset_mask() > 0] == pytest.approx(248.375))


def test_windowed_geotiff_large_fixture_has_seamless_tiled_output(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    height, width = 97, 83
    yy, xx = np.mgrid[:height, :width]
    image = ((yy * 23 + xx * 17) % 4095).astype(np.uint16)
    valid = np.ones((height, width), dtype=bool)
    valid[:, 41] = False
    source = tmp_path / "windowed_source.tif"
    output = tmp_path / "windowed_x2.tif"
    _write_geotiff(source, image[None], nodata=65535, valid_mask=valid)
    process_image(source, output, scale=2, model="interpolation", tile_size=31, halo=2)
    whole, _ = process_array_tiled(
        image[..., None],
        valid,
        route=route_model(inspect_image(source), scale=2, model="interpolation"),
        tile_size=max(height, width),
        halo=2,
    )
    with rasterio.open(output) as result:
        assert result.width == width * 2 and result.height == height * 2
        output_data = result.read(1)
        assert np.array_equal(output_data[whole.valid_mask], whole.data[..., 0][whole.valid_mask])
        assert np.all(output_data[~whole.valid_mask] == 65535)
        assert np.array_equal(result.dataset_mask() > 0, whole.valid_mask)
