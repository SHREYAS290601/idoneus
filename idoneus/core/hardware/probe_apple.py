"""Apple Silicon hardware probe.

The probe reports facts only: chip name and unified memory. Mapping to a supported
profile is delegated to authored wedge rules, so unknown Macs return ``None`` instead
of being guessed from RAM size.
"""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass

from ..enums import DataSource
from ..hardware.loader import load_hardware
from ..schemas import HardwareProfile


@dataclass(frozen=True)
class AppleReading:
    chip_name: str
    unified_memory_gib: float


@dataclass(frozen=True)
class _SystemProfilerHardware:
    chip_name: str | None
    memory_gib: float | None


def _run_sysctl(name: str) -> str | None:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", name],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return value or None


def _parse_memory_gib(raw: str) -> float | None:
    parts = raw.strip().split()
    if not parts:
        return None
    try:
        value = float(parts[0])
    except ValueError:
        return None
    unit = parts[1].upper() if len(parts) > 1 else "GB"
    if unit.startswith("TB"):
        return value * 1024
    if unit.startswith("MB"):
        return value / 1024
    return value


def _system_profiler_hardware() -> _SystemProfilerHardware:
    try:
        proc = subprocess.run(
            ["system_profiler", "SPHardwareDataType"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _SystemProfilerHardware(chip_name=None, memory_gib=None)
    if proc.returncode != 0:
        return _SystemProfilerHardware(chip_name=None, memory_gib=None)
    chip_name: str | None = None
    memory_gib: float | None = None
    for line in proc.stdout.splitlines():
        key, sep, value = line.strip().partition(":")
        if not sep:
            continue
        if key in {"Chip", "Processor Name"} and value.strip():
            chip_name = value.strip()
        elif key == "Memory" and value.strip():
            memory_gib = _parse_memory_gib(value)
    return _SystemProfilerHardware(chip_name=chip_name, memory_gib=memory_gib)


def _system_profiler_chip_name() -> str | None:
    return _system_profiler_hardware().chip_name


def _apple_chip_name() -> str | None:
    return _system_profiler_chip_name() or _run_sysctl("machdep.cpu.brand_string")


def _unified_memory_gib() -> float | None:
    raw = _run_sysctl("hw.memsize")
    if raw is not None:
        try:
            return int(raw) / (1024**3)
        except ValueError:
            pass
    return _system_profiler_hardware().memory_gib


def read_apple_hardware() -> AppleReading | None:
    """Return raw Apple Silicon facts, or ``None`` outside supported probe conditions."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    chip_name = _apple_chip_name()
    unified_memory_gib = _unified_memory_gib()
    if chip_name is None or unified_memory_gib is None:
        return None
    return AppleReading(chip_name=chip_name, unified_memory_gib=unified_memory_gib)


def probe_apple_hardware() -> HardwareProfile | None:
    """Return a normalized Apple profile when authored wedge rules match."""
    reading = read_apple_hardware()
    if reading is None:
        return None

    from ..wedge.loader import match_apple_hardware_id

    hardware_id = match_apple_hardware_id(
        reading.chip_name, reading.unified_memory_gib
    )
    if hardware_id is None:
        return None

    vendored = load_hardware(hardware_id)
    if vendored is None:
        return None

    return vendored.model_copy(
        update={
            "name": reading.chip_name,
            "unified_memory_gb": reading.unified_memory_gib,
            "ram_gb": reading.unified_memory_gib,
            "source": DataSource.PROBED,
        }
    )
