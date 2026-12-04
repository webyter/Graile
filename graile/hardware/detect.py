"""Hardware detection.

Everything Graile schedules - batch sizes, thread counts, precision, whether a
GPU path is even offered - is derived from what is actually present. Detection
never installs anything and never assumes a capability:

* CUDA is reported only when a CUDA-capable device is visible to torch.
* ROCm is reported only when torch itself was built with HIP support. An AMD
  card being present proves nothing about official ROCm compatibility.
* AVX/AVX2/AVX-512 come from the kernel's view of the CPU flags.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

from graile.core import paths
from graile.core.logging import get_logger

log = get_logger(__name__)

#: Instruction-set flags we care about, in the order they are reported.
WATCHED_FLAGS = (
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx512f",
    "avx512bw",
    "avx512_vnni",
    "avx512_bf16",
    "amx_bf16",
    "neon",
)


def _round(value: float, places: int = 2) -> float:
    return round(float(value), places)


@dataclass
class GpuInfo:
    index: int
    name: str
    vendor: str
    total_vram_gb: float
    driver: str | None = None
    backends: list[str] = field(default_factory=list)
    temperature_c: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareProfile:
    """A snapshot of the machine Graile is running on."""

    os_name: str
    os_release: str
    arch: str
    python_version: str
    torch_version: str | None
    cpu_model: str
    physical_cores: int
    logical_cores: int
    features: list[str]
    ram_total_gb: float
    ram_available_gb: float
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    load_average: list[float]
    gpus: list[GpuInfo] = field(default_factory=list)
    cuda_available: bool = False
    rocm_available: bool = False
    mps_available: bool = False
    temperatures_c: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    detected_at: float = field(default_factory=time.time)

    # -- convenience --------------------------------------------------------
    @property
    def has_gpu(self) -> bool:
        return self.cuda_available or self.rocm_available or self.mps_available

    @property
    def preferred_device(self) -> str:
        if self.cuda_available:
            return "cuda"
        if self.mps_available:
            return "mps"
        return "cpu"

    def has_flag(self, name: str) -> bool:
        return name.lower() in self.features

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gpus"] = [g.to_dict() for g in self.gpus]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareProfile:
        payload = dict(data)
        payload["gpus"] = [GpuInfo(**g) for g in payload.get("gpus", [])]
        return cls(**payload)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else paths.hardware_cache_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def summary_lines(self) -> list[str]:
        lines = [
            f"OS          : {self.os_name} {self.os_release} ({self.arch})",
            f"CPU         : {self.cpu_model}",
            f"Cores       : {self.physical_cores} physical / {self.logical_cores} logical",
            f"Features    : {', '.join(self.features) if self.features else 'none reported'}",
            f"RAM         : {self.ram_total_gb:.1f} GB total, "
            f"{self.ram_available_gb:.1f} GB available",
            f"Disk        : {self.disk_free_gb:.1f} GB free of {self.disk_total_gb:.1f} GB "
            f"({self.disk_path})",
            f"Load        : {', '.join(f'{v:.2f}' for v in self.load_average)}",
            f"Python/torch: {self.python_version} / {self.torch_version or 'not installed'}",
        ]
        if self.gpus:
            for gpu in self.gpus:
                lines.append(
                    f"GPU {gpu.index}       : {gpu.name} ({gpu.vendor}), "
                    f"{gpu.total_vram_gb:.1f} GB VRAM"
                    + (f", backends: {', '.join(gpu.backends)}" if gpu.backends else "")
                )
        else:
            lines.append("GPU         : none detected")
        backends = []
        if self.cuda_available:
            backends.append("CUDA")
        if self.rocm_available:
            backends.append("ROCm")
        if self.mps_available:
            backends.append("MPS")
        lines.append(f"Backends    : {', '.join(backends) if backends else 'CPU only'}")
        if self.temperatures_c:
            lines.append(
                "Temperatures: "
                + ", ".join(f"{k}={v:.1f}C" for k, v in sorted(self.temperatures_c.items()))
            )
        for note in self.notes:
            lines.append(f"Note        : {note}")
        return lines


# --------------------------------------------------------------------------
# probes
# --------------------------------------------------------------------------
def _read_cpuinfo() -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    for line in text.splitlines():
        if not line.strip():
            break
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip().lower()] = value.strip()
    return info


def _cpu_model(cpuinfo: dict[str, str]) -> str:
    for key in ("model name", "hardware", "cpu model", "processor"):
        if key in cpuinfo and cpuinfo[key]:
            return cpuinfo[key]
    return platform.processor() or platform.machine() or "unknown CPU"


def _cpu_features(cpuinfo: dict[str, str]) -> list[str]:
    raw = cpuinfo.get("flags", "") or cpuinfo.get("features", "")
    present = {token.lower() for token in raw.split()}
    # amx_bf16 appears as "amx_bf16" on newer kernels, "amx-bf16" on some.
    present |= {token.replace("-", "_").lower() for token in raw.split()}
    return [flag for flag in WATCHED_FLAGS if flag in present]


def _physical_cores() -> int:
    physical = psutil.cpu_count(logical=False)
    return int(physical or psutil.cpu_count(logical=True) or 1)


def _disk_stats(path: Path) -> tuple[float, float]:
    try:
        usage = shutil.disk_usage(path)
        gib = 1024**3
        return usage.total / gib, usage.free / gib
    except OSError:
        return 0.0, 0.0


def _thermal_zones() -> dict[str, float]:
    temps: dict[str, float] = {}
    base = Path("/sys/class/thermal")
    if not base.is_dir():
        return temps
    for zone in sorted(base.glob("thermal_zone*")):
        try:
            label = (zone / "type").read_text(encoding="utf-8").strip()
            raw = float((zone / "temp").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        celsius = raw / 1000.0 if raw > 1000 else raw
        if -40.0 < celsius < 200.0:
            temps[label or zone.name] = _round(celsius, 1)
    return temps


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - env specific
        log.debug("probe %s failed: %s", cmd[0], exc)
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _nvidia_gpus() -> list[GpuInfo]:
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus: list[GpuInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
            vram_gb = float(parts[2]) / 1024.0
        except ValueError:
            continue
        temp = None
        if len(parts) > 4:
            try:
                temp = float(parts[4])
            except ValueError:
                temp = None
        gpus.append(
            GpuInfo(
                index=index,
                name=parts[1],
                vendor="nvidia",
                total_vram_gb=_round(vram_gb),
                driver=parts[3] if len(parts) > 3 else None,
                temperature_c=temp,
            )
        )
    return gpus


def _amd_gpus() -> list[GpuInfo]:
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not out:
        return []
    gpus: list[GpuInfo] = []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    for index, (card, payload) in enumerate(sorted(data.items())):
        if not isinstance(payload, dict):
            continue
        name = ""
        vram_bytes = 0.0
        for key, value in payload.items():
            low = key.lower()
            if "card series" in low or "card model" in low or "card sku" in low:
                name = str(value)
            elif "vram total" in low or "vram total memory" in low:
                try:
                    vram_bytes = float(str(value).split()[0])
                except (ValueError, IndexError):
                    pass
        gpus.append(
            GpuInfo(
                index=index,
                name=name or card.replace("card", "AMD GPU "),
                vendor="amd",
                total_vram_gb=_round(vram_bytes / 1024**3),
                driver=None,
                notes=(
                    "ROCm support depends on AMD's official compatibility list; "
                    "Graile does not assume it"
                ),
            )
        )
    return gpus


def _torch_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "torch_version": None,
        "cuda_available": False,
        "rocm_available": False,
        "mps_available": False,
        "gpu_count": 0,
        "hip_version": None,
        "bf16_cuda": False,
    }
    try:
        import torch
    except Exception as exc:  # pragma: no cover - torch is a hard dependency
        log.warning("torch is not importable: %s", exc)
        return status

    status["torch_version"] = getattr(torch, "__version__", None)
    hip = getattr(getattr(torch, "version", None), "hip", None)
    status["hip_version"] = hip
    try:
        status["cuda_available"] = bool(torch.cuda.is_available())
        status["gpu_count"] = int(torch.cuda.device_count()) if status["cuda_available"] else 0
        if status["cuda_available"]:
            status["bf16_cuda"] = bool(torch.cuda.is_bf16_supported())
    except Exception:  # pragma: no cover - driver issues
        status["cuda_available"] = False
    status["rocm_available"] = bool(hip) and bool(status["cuda_available"])
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    try:
        status["mps_available"] = bool(mps and mps.is_available())
    except Exception:  # pragma: no cover
        status["mps_available"] = False
    return status


def detect(disk_path: str | Path | None = None) -> HardwareProfile:
    """Probe the machine. Cheap enough (well under a second) to call often."""
    cpuinfo = _read_cpuinfo()
    torch_status = _torch_status()

    gpus = _nvidia_gpus()
    amd = _amd_gpus()
    if not gpus:
        gpus = amd
    else:
        gpus.extend(amd)

    if torch_status["cuda_available"]:
        backend = "rocm" if torch_status["rocm_available"] else "cuda"
        for gpu in gpus:
            if gpu.vendor in ("nvidia", "amd") and backend not in gpu.backends:
                gpu.backends.append(backend)
    if torch_status["mps_available"]:
        gpus.append(
            GpuInfo(
                index=len(gpus),
                name="Apple GPU (MPS)",
                vendor="apple",
                total_vram_gb=0.0,
                backends=["mps"],
                notes="Unified memory; VRAM is shared with system RAM",
            )
        )

    total_ram = psutil.virtual_memory().total / 1024**3
    available_ram = psutil.virtual_memory().available / 1024**3
    disk_total, disk_free = _disk_stats(paths.home() if disk_path is None else Path(disk_path))

    temperatures = _thermal_zones()
    for gpu in gpus:
        if gpu.temperature_c is not None:
            temperatures[f"gpu{gpu.index}"] = gpu.temperature_c

    notes: list[str] = []
    if gpus and any(g.vendor == "amd" for g in gpus) and not torch_status["rocm_available"]:
        notes.append(
            "AMD GPU present but torch has no ROCm build active: GPU training is not offered"
        )
    if not torch_status["cuda_available"] and any(g.vendor == "nvidia" for g in gpus):
        notes.append("NVIDIA GPU present but CUDA is unavailable to torch; using CPU")
    if not gpus and torch_status["cuda_available"]:
        notes.append("torch reports CUDA but nvidia-smi gave no details")

    profile = HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        arch=platform.machine(),
        python_version=platform.python_version(),
        torch_version=torch_status["torch_version"],
        cpu_model=_cpu_model(cpuinfo),
        physical_cores=_physical_cores(),
        logical_cores=int(psutil.cpu_count(logical=True) or 1),
        features=_cpu_features(cpuinfo),
        ram_total_gb=_round(total_ram, 1),
        ram_available_gb=_round(available_ram, 1),
        disk_path=str(paths.home() if disk_path is None else Path(disk_path)),
        disk_total_gb=_round(disk_total, 1),
        disk_free_gb=_round(disk_free, 1),
        load_average=[_round(v, 2) for v in os.getloadavg()] if hasattr(os, "getloadavg") else [],
        gpus=gpus,
        cuda_available=torch_status["cuda_available"],
        rocm_available=torch_status["rocm_available"],
        mps_available=torch_status["mps_available"],
        temperatures_c=temperatures,
        notes=notes,
    )
    return profile


def save_profile(profile: HardwareProfile, path: str | Path | None = None) -> Path:
    return profile.save(path)


def load_profile(path: str | Path | None = None) -> HardwareProfile | None:
    target = Path(path) if path else paths.hardware_cache_path()
    if not target.exists():
        return None
    try:
        return HardwareProfile.from_dict(json.loads(target.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, TypeError) as exc:
        log.warning("could not read hardware cache %s: %s", target, exc)
        return None
