"""GPU probe via nvidia-smi (mocked — no GPU required in CI)."""

from unittest.mock import patch

import idoneus.core.hardware.probe_apple as probe_apple_module
from idoneus.core.enums import DataSource
from idoneus.core.hardware.probe import (
    _GpuReading,
    _match_wedge_hardware_id,
    _system_ram_gb,
    probe_local_hardware,
)
from idoneus.core.hardware.probe_apple import AppleReading, probe_apple_hardware


def test_match_wedge_by_name():
    assert _match_wedge_hardware_id("NVIDIA GeForce RTX 4090", 24576) == "rtx_4090"
    assert _match_wedge_hardware_id("GeForce RTX 3060", 12288) == "rtx_3060"
    assert _match_wedge_hardware_id("GeForce RTX 5070", 12288) == "rtx_5070"


def test_match_wedge_refuses_ambiguous_vram_only():
    assert _match_wedge_hardware_id("Unknown GPU", 12288) is None
    assert _match_wedge_hardware_id("Unknown GPU", 24576) is None


@patch("idoneus.core.hardware.probe._system_ram_gb", return_value=64.0)
@patch(
    "idoneus.core.hardware.probe._run_nvidia_smi",
    return_value=_GpuReading("NVIDIA GeForce RTX 4090", 24576.0, "550.54"),
)
def test_probe_local_hardware_returns_probed_profile(_smi, _ram):
    hw = probe_local_hardware()
    assert hw is not None
    assert hw.hardware_id == "rtx_4090"
    assert hw.source is DataSource.PROBED
    assert hw.ram_gb == 64.0
    assert hw.vram_gb == 24.0
    assert hw.memory_bandwidth_gbps == 1008
    assert hw.fp8 is True


@patch("idoneus.core.hardware.probe._run_nvidia_smi", return_value=None)
@patch("idoneus.core.hardware.probe_apple.probe_apple_hardware", return_value=None)
def test_probe_local_hardware_none_without_nvidia_smi(_apple, _smi):
    assert probe_local_hardware() is None


@patch(
    "idoneus.core.hardware.probe_apple.read_apple_hardware",
    return_value=AppleReading("Apple M3 Max", 36.0),
)
def test_probe_apple_hardware_returns_probed_profile(_read):
    hw = probe_apple_hardware()
    assert hw is not None
    assert hw.hardware_id == "m3_max_36gb"
    assert hw.source is DataSource.PROBED
    assert hw.vram_gb is None
    assert hw.unified_memory_gb == 36.0
    assert hw.ram_gb == 36.0
    assert hw.cuda is False
    assert hw.memory_bandwidth_gbps == 300
    assert hw.engine_maturity == "metal_llama_cpp"


@patch(
    "idoneus.core.hardware.probe_apple.read_apple_hardware",
    return_value=AppleReading("Apple M4 Pro", 24.0),
)
def test_probe_apple_hardware_refuses_unknown_mac(_read):
    assert probe_apple_hardware() is None


@patch("idoneus.core.hardware.probe_apple._run_sysctl", return_value=None)
@patch(
    "idoneus.core.hardware.probe_apple._system_profiler_hardware",
    return_value=probe_apple_module._SystemProfilerHardware("Apple M4", 16.0),
)
@patch("platform.machine", return_value="arm64")
@patch("platform.system", return_value="Darwin")
def test_read_apple_hardware_uses_system_profiler_memory(_system, _machine, _sp, _sysctl):
    reading = probe_apple_module.read_apple_hardware()
    assert reading == AppleReading("Apple M4", 16.0)


@patch("platform.system", return_value="Linux")
def test_system_ram_linux(_system):
    with patch("builtins.open", create=True) as mock_open:
        mock_open.return_value.__enter__.return_value = iter(["MemTotal:       33554432 kB\n"])
        assert _system_ram_gb() == 32.0
