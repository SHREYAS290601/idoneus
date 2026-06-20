"""Local hardware probe via nvidia-smi or Apple system tools (no network).

Pure: subprocess + parsing only. Returns ``None`` when probing is unavailable or the
hardware is outside the curated wedge — callers fall back to explicit flags (CLI exit
4) rather than guessing a profile.
"""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass

from ..enums import DataSource
from ..hardware.loader import load_hardware
from ..schemas import HardwareProfile

_NVIDIA_SMI_QUERY = (
    "name,memory.total,driver_version",
)


@dataclass(frozen=True)
class _GpuReading:
    name: str
    vram_mib: float
    driver_version: str | None


def _run_nvidia_smi() -> _GpuReading | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={_NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None

    name = parts[0]
    try:
        vram_mib = float(parts[1])
    except ValueError:
        return None
    driver = parts[2] if len(parts) > 2 and parts[2] else None
    return _GpuReading(name=name, vram_mib=vram_mib, driver_version=driver)


def _system_ram_gb() -> float | None:
    system = platform.system()
    if system == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        try:
            return int(proc.stdout.strip()) / (1024**3)
        except ValueError:
            return None

    if system == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kib = int(line.split()[1])
                        return kib / (1024**2)
        except (OSError, ValueError):
            return None
    return None


def _match_wedge_hardware_id(gpu_name: str, vram_mib: float) -> str | None:
    """Map an nvidia-smi reading to a wedge ``hardware_id`` (delegates to wedge rules)."""
    from ..wedge.loader import match_nvidia_hardware_id

    return match_nvidia_hardware_id(gpu_name, vram_mib)


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "gpu"


def _merge_probed_nvidia(
    hardware_id: str, reading: _GpuReading, ram_gb: float | None
) -> HardwareProfile | None:
    vendored = load_hardware(hardware_id)
    if vendored is None:
        return None
    return vendored.model_copy(
        update={
            "name": reading.name,
            "vram_gb": reading.vram_mib / 1024.0,
            "ram_gb": ram_gb,
            "source": DataSource.PROBED,
        }
    )


def probe_local_hardware() -> HardwareProfile | None:
    """Best-effort probe of NVIDIA first, then Apple Silicon.

    Returns a normalized ``HardwareProfile`` with ``source=probed`` when the hardware
    maps to the wedge; otherwise ``None``.
    """
    reading = _run_nvidia_smi()
    if reading is None:
        from .probe_apple import probe_apple_hardware

        return probe_apple_hardware()

    hardware_id = _match_wedge_hardware_id(reading.name, reading.vram_mib)
    if hardware_id is None:
        return None

    ram_gb = _system_ram_gb()
    return _merge_probed_nvidia(hardware_id, reading, ram_gb)


def peak_vram_mib() -> float | None:
    """Current GPU memory used (MiB) for the first device, or ``None`` if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return float(proc.stdout.strip().splitlines()[0])
    except ValueError:
        return None
