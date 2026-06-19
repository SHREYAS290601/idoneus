"""Vendored hardware profiles load and validate, fully offline."""

from idoneus.core.enums import DataSource
from idoneus.core.hardware.loader import list_hardware, load_hardware


def test_wedge_gpus_are_vendored():
    assert set(list_hardware()) == {"rtx_3060", "rtx_3090", "rtx_4090"}


def test_load_rtx_4090():
    hw = load_hardware("rtx_4090")
    assert hw is not None
    assert hw.vram_gb == 24
    assert hw.cuda is True
    assert hw.ram_gb is None  # filled by probe later
    assert hw.source is DataSource.VENDORED


def test_rtx_3060_is_12gb():
    assert load_hardware("rtx_3060").vram_gb == 12


def test_unknown_hardware_returns_none():
    assert load_hardware("rtx_5090") is None


def test_all_profiles_validate():
    for hid in list_hardware():
        assert load_hardware(hid) is not None
