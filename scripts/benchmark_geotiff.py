"""Measure windowed GeoTIFF interpolation on a reproducible synthetic raster."""

from __future__ import annotations

import argparse
import ctypes
import json
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_origin

from satvision_ai.unified_processing import process_image


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS layout, using only the standard library."""

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _memory_counters() -> dict[str, int]:
    """Read this process's current and peak working set using Windows PSAPI."""
    if __import__("os").name != "nt":
        raise OSError("this benchmark reports working-set memory through Windows PSAPI")
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        raise ctypes.WinError()
    return {
        "current_working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def _create_fixture(path: Path, width: int, height: int, tile: int) -> int:
    """Write synthetic uint16 GeoTIFF rows without materializing the full raster."""
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": "uint16",
        "nodata": 65535,
        "crs": "EPSG:32610",
        "transform": from_origin(500000, 4100000, 10, 10),
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(path, "w", **profile) as dataset:
        dataset.set_band_description(1, "synthetic_uint16")
        for top in range(0, height, tile):
            row_stop = min(top + tile, height)
            for left in range(0, width, tile):
                col_stop = min(left + tile, width)
                yy, xx = np.mgrid[top:row_stop, left:col_stop]
                block = ((yy * 37 + xx * 19) % 60000).astype(np.uint16)
                dataset.write(block, 1, window=((top, row_stop), (left, col_stop)))
    return width * height * 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=3072)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--scale", type=int, choices=(2, 3), default=2)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--halo", type=int, default=2)
    args = parser.parse_args()
    if min(args.width, args.height, args.tile_size) <= 0 or args.halo < 2:
        parser.error("dimensions/tile size must be positive and halo must be at least two")

    with tempfile.TemporaryDirectory(prefix="satvision-geotiff-benchmark-") as temporary:
        source = Path(temporary) / "synthetic_uint16.tif"
        destination = Path(temporary) / "synthetic_uint16_upscaled.tif"
        input_bytes = _create_fixture(source, args.width, args.height, args.tile_size)
        baseline = _memory_counters()
        started = time.perf_counter()
        result = process_image(
            source,
            destination,
            scale=args.scale,
            model="interpolation",
            device="cpu",
            tile_size=args.tile_size,
            halo=args.halo,
        )
        elapsed = time.perf_counter() - started
        memory = _memory_counters()
        with rasterio.open(destination) as output:
            output_shape = (output.width, output.height)
            output_dtype = output.dtypes[0]
            output_bytes = destination.stat().st_size

        report: dict[str, Any] = {
            "input_kind": "synthetic georeferenced uint16 single-band raster",
            "input_dimensions_width_height": [args.width, args.height],
            "output_dimensions_width_height": list(output_shape),
            "scale": args.scale,
            "tile_size": args.tile_size,
            "halo": args.halo,
            "input_raw_bytes": input_bytes,
            "output_dtype": output_dtype,
            "output_file_bytes": output_bytes,
            "elapsed_seconds": elapsed,
            "baseline_memory_bytes": baseline,
            "after_processing_memory_bytes": memory,
            "peak_delta_from_preprocessing_high_water_bytes": max(
                0,
                memory["peak_working_set_bytes"] - baseline["peak_working_set_bytes"],
            ),
            "processing_result": result.to_dict(),
            "note": "Synthetic software benchmark only; it is not a satellite-data quality evaluation.",
        }
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
