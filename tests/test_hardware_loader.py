"""Vendored hardware profiles load and validate, fully offline."""

from idoneus.core.enums import DataSource
from idoneus.core.hardware.loader import list_hardware, load_hardware
from idoneus.core.wedge.loader import wedge_hardware_ids


def test_wedge_gpus_are_vendored():
    assert set(list_hardware()) == set(wedge_hardware_ids())


def test_load_rtx_4090():
    hw = load_hardware("rtx_4090")
    assert hw is not None
    assert hw.vram_gb == 24
    assert hw.cuda is True
    assert hw.ram_gb is None  # filled by probe later
    assert hw.source is DataSource.VENDORED


def test_rtx_3060_is_12gb():
    assert load_hardware("rtx_3060").vram_gb == 12


def test_apple_profile_uses_unified_memory():
    hw = load_hardware("m3_max_36gb")
    assert hw is not None
    assert hw.vram_gb is None
    assert hw.unified_memory_gb == 36
    assert hw.memory_capacity_gib == 36
    assert hw.cuda is False
    assert hw.hardware_class == "apple_silicon"


def test_accelerator_optional_fields_load():
    hw = load_hardware("rtx_5090")
    assert hw is not None
    assert hw.memory_bandwidth_gbps == 1792
    assert hw.fp8 is True
    assert hw.fp4 is True
    assert hw.engine_maturity == "full"


def test_degraded_engine_maturity_loads():
    hw = load_hardware("gtx_1080_ti")
    assert hw is not None
    assert hw.cuda is True
    assert hw.engine_maturity == "llama_cpp_only"


def test_unknown_hardware_returns_none():
    assert load_hardware("rtx_6090") is None


def test_all_profiles_validate():
    for hid in list_hardware():
        assert load_hardware(hid) is not None
