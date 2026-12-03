"""Print a robust, machine-readable summary of the local ML environment."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys


def main() -> int:
    report: dict[str, object] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os": platform.platform(),
        "pytorch_version": None,
        "cuda_available_to_pytorch": False,
        "gpu_name": None,
        "gpu_vram_bytes": None,
        "nvidia_smi": None,
    }
    try:
        import torch  # type: ignore[import-not-found]

        report["pytorch_version"] = torch.__version__
        try:
            available = bool(torch.cuda.is_available())
            report["cuda_available_to_pytorch"] = available
            if available:
                index = torch.cuda.current_device()
                report["gpu_name"] = torch.cuda.get_device_name(index)
                report["gpu_vram_bytes"] = int(torch.cuda.get_device_properties(index).total_memory)
        except Exception as exc:  # noqa: BLE001 - diagnostics must report broken CUDA installs.
            report["pytorch_cuda_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - missing/broken optional Torch must not crash diagnostics.
        report["pytorch_error"] = f"{type(exc).__name__}: {exc}"

    executable = shutil.which("nvidia-smi")
    if executable is None:
        report["nvidia_smi"] = "not found"
    else:
        try:
            completed = subprocess.run(
                [executable, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            report["nvidia_smi"] = completed.stdout.strip() or completed.stderr.strip()
            if completed.returncode != 0:
                report["nvidia_smi_error"] = f"exit code {completed.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia_smi"] = f"unavailable: {exc}"
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
