"""Shared loader for vendored YAML (authored tier).

One place for the read+validate step so the three loaders (hardware, metadata,
compat) don't each re-implement it. Vendored data is immutable static source, so the
parse+validate result is cached; returned models are frozen, so sharing is safe. No
network — this only ever touches files inside the package.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@cache
def _parse(path: Path, schema: type[T]) -> T:
    data = yaml.safe_load(path.read_text()) or {}
    return schema(**data)


def load_one(path: Path, schema: type[T]) -> T | None:
    """Load+validate a single vendored YAML file, or ``None`` if it does not exist."""
    if not path.is_file():
        return None
    return _parse(path, schema)


def list_stems(directory: Path) -> list[str]:
    """Sorted ids (file stems) of all ``*.yaml`` files in ``directory``."""
    return sorted(p.stem for p in directory.glob("*.yaml"))
