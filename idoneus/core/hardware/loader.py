"""Load vendored hardware profiles from authored YAML (offline, no probe).

The local hardware probe (``idoneus profile``) is Phase 6; this milestone only reads
the curated profiles that ship with the package. A missing id returns ``None`` rather
than guessing a profile.
"""

from __future__ import annotations

from idoneus import paths

from ..datafiles import list_stems, load_one
from ..schemas import HardwareProfile


def load_hardware(hardware_id: str) -> HardwareProfile | None:
    """Return the vendored profile for ``hardware_id``, or ``None`` if not curated."""
    return load_one(paths.HARDWARE_DIR / f"{hardware_id}.yaml", HardwareProfile)


def list_hardware() -> list[str]:
    """All vendored hardware ids, sorted."""
    return list_stems(paths.HARDWARE_DIR)
