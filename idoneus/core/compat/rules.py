"""Load the authored runtime x quantization compatibility table."""

from __future__ import annotations

from functools import lru_cache

import yaml

from idoneus import paths

from ..schemas import CompatRule


@lru_cache(maxsize=1)
def load_rules() -> tuple[CompatRule, ...]:
    """All authored compatibility rules (cached; the table is static data)."""
    path = paths.COMPAT_DIR / "runtime_quant.yaml"
    data = yaml.safe_load(path.read_text()) or {}
    return tuple(CompatRule(**row) for row in data.get("rules", []))
