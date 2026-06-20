"""Filesystem locations for the three provenance tiers (see Data_Model.md §4).

This module resolves *paths only* — it performs no I/O at import time and never
touches the network. The provenance wall is reinforced by location:

- vendored authored data ships inside the package (``idoneus/data``);
- fetched metadata lives under the OS *cache* dir (disposable, re-fetchable);
- measured benchmarks live under the OS *data* dir (precious, never auto-deleted).

The cache/data helpers exist now so later phases (metadata fetch cache in Phase 4,
SQLite benchmark store in Phase 4) cannot accidentally co-mingle the tiers. The
SQLite file must never be placed under the cache dir.
"""

from __future__ import annotations

import os
from pathlib import Path

import platformdirs

_APP_NAME = "idoneus"

#: Env overrides so the CLI and tests can redirect the OS dirs (e.g. to a temp path)
#: without touching a user's real cache/data. The provenance wall still holds: the
#: SQLite store separately refuses any path under the cache dir.
_DATA_DIR_ENV = "IDONEUS_DATA_DIR"
_CACHE_DIR_ENV = "IDONEUS_CACHE_DIR"

#: Authored, vendored source-of-truth data shipped with the package.
DATA_DIR: Path = Path(__file__).resolve().parent / "data"
WEDGE_PATH: Path = DATA_DIR / "wedge.yaml"
MODELS_DIR: Path = DATA_DIR / "models"
HARDWARE_DIR: Path = DATA_DIR / "hardware"
COMPAT_DIR: Path = DATA_DIR / "compat"


def cache_dir() -> Path:
    """OS cache dir for fetched metadata (disposable). Not created here.

    Honors ``IDONEUS_CACHE_DIR`` so tests/CI can redirect it to a temp path.
    """
    override = os.environ.get(_CACHE_DIR_ENV)
    return Path(override) if override else Path(platformdirs.user_cache_dir(_APP_NAME))


def data_dir() -> Path:
    """OS data dir for the measured SQLite store (precious). Not created here.

    Honors ``IDONEUS_DATA_DIR`` so tests/CI can redirect it to a temp path.
    """
    override = os.environ.get(_DATA_DIR_ENV)
    return Path(override) if override else Path(platformdirs.user_data_dir(_APP_NAME))


def sqlite_path() -> Path:
    """Path to the measured-benchmark SQLite DB (Phase 4). Always in the data dir."""
    return data_dir() / "idoneus.sqlite"
