"""Load vendored hardware profiles from authored YAML (offline, no probe).

The local hardware probe (``idoneus profile``) is Phase 6; this milestone only reads
the curated profiles that ship with the package. A missing id returns ``None`` rather
than guessing a profile.
"""

from __future__ import annotations

import yaml

from idoneus import paths

from ..schemas import HardwareProfile


def load_hardware(hardware_id: str) -> HardwareProfile | None:
    """Return the vendored profile for ``hardware_id``, or ``None`` if not curated."""
    path = paths.HARDWARE_DIR / f"{hardware_id}.yaml"
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text())
    return HardwareProfile(**data)


def list_hardware() -> list[str]:
    """All vendored hardware ids, sorted."""
    return sorted(p.stem for p in paths.HARDWARE_DIR.glob("*.yaml"))
