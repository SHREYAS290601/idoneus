"""Derive a per-machine coarse-scalar calibration from measured rows (Benchmark_Schema §5).

    for each measured row:  ratio = measured_peak_vram / raw_estimate
    correction_factor = mean(ratios)            # MVP: coarse scalar

The factor adjusts future *estimates*; it never rewrites a measured row, and it is
explicitly coarse — a scalar learned from chat-sized benchmarks is least reliable at
long context, which the notes record (Architecture.md §11, Data_Model.md §6.5). Rows
whose model is not curated, or that lack a peak-VRAM measurement, are skipped (we cannot
form a ratio without a raw estimate and a measured value). Pure: no AI, no network.
"""

from __future__ import annotations

from datetime import UTC, datetime

from ..benchmark.store import BenchmarkStore
from ..feasibility.memory import estimate_total
from ..metadata.loader import load_model
from ..schemas import BenchmarkRow, Calibration


class CalibrationError(RuntimeError):
    """Raised when there is no usable measured evidence to calibrate from."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ratio(row: BenchmarkRow) -> float | None:
    """measured_peak_vram / raw (uncalibrated) estimate, or None if not computable."""
    if row.peak_vram_gb is None:
        return None
    model = load_model(row.model_id)
    if model is None:  # non-curated model — no raw estimate to compare against
        return None
    raw = estimate_total(
        model, row.quantization, row.runtime, row.context_tokens, row.batch_size
    )
    return row.peak_vram_gb / raw.point_gib


def derive_calibration(
    rows: list[BenchmarkRow],
    hardware_id: str,
    learned_at: str | None = None,
) -> Calibration:
    """Aggregate measured rows into a coarse-scalar ``Calibration`` for one machine."""
    ratios = [r for r in (_ratio(row) for row in rows) if r is not None]
    if not ratios:
        raise CalibrationError(
            f"no usable measured rows to calibrate {hardware_id!r}"
        )
    factor = sum(ratios) / len(ratios)
    return Calibration(
        hardware_id=hardware_id,
        correction_factor=factor,
        scope="coarse_scalar",
        n_samples=len(ratios),
        basis=f"{len(ratios)} measured config(s) on {hardware_id}",
        learned_at=learned_at or _utc_now_iso(),
        notes=(
            "coarse scalar; least reliable for long-context configs — verify those "
            "with `idoneus benchmark`"
        ),
    )


def calibrate(
    store: BenchmarkStore,
    hardware_id: str,
    learned_at: str | None = None,
) -> Calibration:
    """Derive a calibration from the machine's measured rows and persist it."""
    rows = store.benchmarks_for_hardware(hardware_id)
    cal = derive_calibration(rows, hardware_id, learned_at)
    store.append_calibration(cal)
    return cal
