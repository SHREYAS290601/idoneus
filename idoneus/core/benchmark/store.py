"""Append-only SQLite store for the *measured* tier (Data_Model.md §6.4-6.5).

This is the precious tier of the provenance wall: measured benchmarks and the
calibration derived from them. Rows are **append-only** — a re-run is a new row, never
an overwrite (Benchmark_Schema.md §2). The file lives in the OS *data* dir, never the
cache dir; the store refuses a cache-dir path to keep the wall intact in code, not just
by convention.

The store is pure local file I/O — no network. ``db_path`` is injectable so tests use a
temp file and never touch the user's real data dir; production defaults to
``paths.sqlite_path()``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from idoneus import paths

from ..schemas import BenchmarkRow, Calibration

_BENCHMARK_COLUMNS = (
    "model_id",
    "quantization",
    "runtime",
    "runtime_version",
    "hardware_id",
    "driver_version",
    "context_tokens",
    "output_tokens",
    "batch_size",
    "ttft_ms",
    "tokens_per_sec",
    "peak_vram_gb",
    "peak_ram_gb",
    "source",
    "confidence",
    "measured_at",
)

_CALIBRATION_COLUMNS = (
    "hardware_id",
    "correction_factor",
    "scope",
    "n_samples",
    "basis",
    "learned_at",
    "notes",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS benchmark (
  id              INTEGER PRIMARY KEY,
  model_id        TEXT    NOT NULL,
  quantization    TEXT    NOT NULL,
  runtime         TEXT    NOT NULL,
  runtime_version TEXT,
  hardware_id     TEXT    NOT NULL,
  driver_version  TEXT,
  context_tokens  INTEGER NOT NULL,
  output_tokens   INTEGER NOT NULL,
  batch_size      INTEGER NOT NULL DEFAULT 1,
  ttft_ms         REAL,
  tokens_per_sec  REAL,
  peak_vram_gb    REAL,
  peak_ram_gb     REAL,
  source          TEXT    NOT NULL DEFAULT 'local_benchmark',
  confidence      TEXT    NOT NULL DEFAULT 'measured',
  measured_at     TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_benchmark_match
  ON benchmark (model_id, quantization, runtime, hardware_id, context_tokens);

CREATE TABLE IF NOT EXISTS calibration (
  id                INTEGER PRIMARY KEY,
  hardware_id       TEXT    NOT NULL,
  correction_factor REAL    NOT NULL,
  scope             TEXT    NOT NULL DEFAULT 'coarse_scalar',
  n_samples         INTEGER NOT NULL,
  basis             TEXT,
  learned_at        TEXT    NOT NULL,
  notes             TEXT
);
"""


class BenchmarkStore:
    """Append-only access to the measured SQLite store."""

    def __init__(self, db_path: Path | None = None) -> None:
        path = db_path if db_path is not None else paths.sqlite_path()
        self._guard_not_cache_dir(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = path
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    @staticmethod
    def _guard_not_cache_dir(path: Path) -> None:
        cache = paths.cache_dir().resolve()
        try:
            inside_cache = path.resolve().is_relative_to(cache)
        except (OSError, ValueError):  # pragma: no cover - resolve edge cases
            inside_cache = False
        if inside_cache:
            raise ValueError(
                "the measured SQLite store must never live under the cache dir "
                "(provenance wall, Data_Model.md §4)"
            )

    # ----------------------------------------------------------------- writes
    def append_benchmark(self, row: BenchmarkRow) -> int:
        """Append one measured row; returns its id. Never overwrites."""
        values = [_scalar(getattr(row, col)) for col in _BENCHMARK_COLUMNS]
        placeholders = ", ".join("?" for _ in _BENCHMARK_COLUMNS)
        cur = self._conn.execute(
            f"INSERT INTO benchmark ({', '.join(_BENCHMARK_COLUMNS)}) "
            f"VALUES ({placeholders})",
            values,
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def append_calibration(self, cal: Calibration) -> int:
        """Append one derived calibration; returns its id."""
        values = [_scalar(getattr(cal, col)) for col in _CALIBRATION_COLUMNS]
        placeholders = ", ".join("?" for _ in _CALIBRATION_COLUMNS)
        cur = self._conn.execute(
            f"INSERT INTO calibration ({', '.join(_CALIBRATION_COLUMNS)}) "
            f"VALUES ({placeholders})",
            values,
        )
        self._conn.commit()
        return int(cur.lastrowid)

    # ------------------------------------------------------------------ reads
    def benchmarks_for(
        self, model_id: str, quantization: str, runtime: str
    ) -> list[BenchmarkRow]:
        """All measured rows for one (model, quant, runtime), newest first."""
        # id is monotonic for an append-only table, so it is a reliable chronological
        # order independent of measured_at string formatting (Z vs +00:00).
        rows = self._conn.execute(
            "SELECT * FROM benchmark WHERE model_id = ? AND quantization = ? "
            "AND runtime = ? ORDER BY id DESC",
            (model_id, quantization, runtime),
        ).fetchall()
        return [_to_benchmark(r) for r in rows]

    def benchmarks_for_hardware(self, hardware_id: str) -> list[BenchmarkRow]:
        """All measured rows for one machine (used by calibrate)."""
        rows = self._conn.execute(
            "SELECT * FROM benchmark WHERE hardware_id = ? ORDER BY id",
            (hardware_id,),
        ).fetchall()
        return [_to_benchmark(r) for r in rows]

    def latest_calibration(self, hardware_id: str) -> Calibration | None:
        """The most recently learned calibration for a machine, if any."""
        row = self._conn.execute(
            "SELECT * FROM calibration WHERE hardware_id = ? ORDER BY id DESC LIMIT 1",
            (hardware_id,),
        ).fetchone()
        return _to_calibration(row) if row is not None else None

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> BenchmarkStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _scalar(value: object) -> object:
    """StrEnum -> its string value; everything else unchanged (for sqlite binding)."""
    return value.value if hasattr(value, "value") else value


def _to_benchmark(row: sqlite3.Row) -> BenchmarkRow:
    return BenchmarkRow(**{col: row[col] for col in _BENCHMARK_COLUMNS})


def _to_calibration(row: sqlite3.Row) -> Calibration:
    return Calibration(**{col: row[col] for col in _CALIBRATION_COLUMNS})
