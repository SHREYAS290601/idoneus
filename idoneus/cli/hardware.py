"""Resolve hardware from flags into a HardwareProfile (CLI_Design.md §3, Agents §3.2).

Two paths into one normalized profile: a vendored ``--gpu <id>`` (offline, curated), or
declared ``--gpu/--vram/--ram`` flags. The local probe is environment-bound; this module
provides a best-effort ``probe_hardware`` that returns ``None`` when no probe is available,
so the ``profile`` command can fall back to exit 4 and ask for flags rather than guessing.
"""

from __future__ import annotations

from ..core.enums import DataSource
from ..core.hardware.loader import load_hardware
from ..core.schemas import HardwareProfile


def resolve_hardware(
    gpu: str | None,
    vram_gb: float | None = None,
    ram_gb: float | None = None,
    cuda: bool = True,
) -> HardwareProfile | None:
    """Build a profile from flags, or ``None`` if there is nothing to build from.

    Order: a vendored id wins (optionally with a declared ``--ram`` added); otherwise a
    declared profile is built from ``--vram`` (+ optional ``--ram``). ``None`` means the
    caller must probe or ask for flags.
    """
    if gpu is not None:
        vendored = load_hardware(gpu)
        if vendored is not None:
            if ram_gb is not None and vendored.ram_gb is None:
                return vendored.model_copy(update={"ram_gb": ram_gb})
            return vendored

    if vram_gb is not None:
        name = gpu or "declared GPU"
        return HardwareProfile(
            hardware_id=gpu or "declared",
            name=name,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            cuda=cuda,
            hardware_class="consumer_gpu",
            source=DataSource.PROBED,
        )

    return None


def probe_hardware() -> HardwareProfile | None:
    """Best-effort local probe via nvidia-smi (see ``core.hardware.probe``).

    Returns ``None`` when nvidia-smi is unavailable or the GPU is outside the curated
    wedge — ``profile`` then falls back to ``--gpu/--vram`` (exit 4).
    """
    from ..core.hardware.probe import probe_local_hardware

    return probe_local_hardware()
