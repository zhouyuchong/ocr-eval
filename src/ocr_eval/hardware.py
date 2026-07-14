from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class HardwareReport:
    system: str
    release: str
    machine: str
    python: str
    cpu_count: int | None
    memory_bytes: int | None
    torch_version: str | None
    cuda_available: bool
    mps_available: bool
    docker_available: bool
    docker_error: str | None
    recommended_runtime: str
    local_model_load_allowed: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def collect_hardware() -> HardwareReport:
    torch_version = None
    cuda = False
    mps = False
    try:
        import torch

        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
        mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        pass

    docker_available = False
    docker_error = None
    if shutil.which("docker"):
        try:
            subprocess.run(
                ["docker", "info"], check=True, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True, timeout=5,
            )
            docker_available = True
        except Exception as exc:
            docker_error = str(exc)
    else:
        docker_error = "docker executable not found"

    memory = _memory_bytes()
    if cuda:
        runtime, allowed, reason = "cuda", True, "CUDA is available"
    elif mps and (memory is None or memory >= 24 * 1024**3):
        runtime, allowed, reason = "mps", True, "MPS is available and memory meets the conservative threshold"
    elif platform.system() == "Darwin" and mps:
        runtime, allowed, reason = "mps", False, "16 GB-class Apple unified memory is below the conservative local threshold for this 8B VLM"
    else:
        runtime, allowed, reason = "cpu", False, "No suitable accelerator was detected"

    return HardwareReport(
        system=platform.system(), release=platform.release(), machine=platform.machine(),
        python=sys.version.split()[0], cpu_count=__import__("os").cpu_count(),
        memory_bytes=memory, torch_version=torch_version, cuda_available=cuda,
        mps_available=mps, docker_available=docker_available, docker_error=docker_error,
        recommended_runtime=runtime, local_model_load_allowed=allowed, reason=reason,
    )


def write_hardware_report(path: Path, report: HardwareReport) -> None:
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n")
