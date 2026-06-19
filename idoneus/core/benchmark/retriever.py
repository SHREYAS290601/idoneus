"""Evidence retrieval over the measured store (Benchmark_Schema.md §3).

The real ``EvidenceProvider`` that Phase 3 left as a seam. It grades a candidate config
+ workload against stored measured rows and returns an ``EvidenceMatch`` whose label is
set *honestly* by the grade:

    exact  same model·quant·runtime·hardware, same context band   -> measured
    near   same model·quant·runtime, different hardware OR adjacent
           context band                                           -> derived_from_similar_benchmark
    none   no comparable row                                       -> estimated

A near match is never upgraded to measured (the ``EvidenceMatch`` validator enforces
this too), and the differing dimension is named so the reporter can be honest about what
was actually measured. Context banding reuses the pinned ``CONTEXT_BANDS``.
"""

from __future__ import annotations

from ..enums import ConfidenceLabel, Quantization, Runtime
from ..evidence.provider import EvidenceGrade, EvidenceMatch, none_match
from ..feasibility import constants as c
from ..schemas import BenchmarkRow
from .store import BenchmarkStore


def _band_index(context_tokens: int) -> int:
    return c.CONTEXT_BANDS.index(c.context_band(context_tokens))


class SqliteEvidenceProvider:
    """Looks up measured evidence in a ``BenchmarkStore`` (implements EvidenceProvider)."""

    def __init__(self, store: BenchmarkStore) -> None:
        self._store = store

    def lookup(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        batch_size: int = 1,
    ) -> EvidenceMatch:
        rows = self._store.benchmarks_for(model_id, quant.value, runtime.value)
        if not rows:
            return none_match("no measured row for this model/quant/runtime")

        target_idx = _band_index(context_tokens)
        best_near: BenchmarkRow | None = None

        for row in rows:
            same_hw = row.hardware_id == hardware_id
            row_idx = _band_index(row.context_tokens)
            if same_hw and row_idx == target_idx:
                return _exact(row)  # exact beats everything; return immediately
            if abs(row_idx - target_idx) <= 1 and best_near is None:
                # different hardware, or same hardware at an adjacent band
                best_near = row

        if best_near is not None:
            return _near(best_near, hardware_id, context_tokens)
        return none_match("nearest measured row is too far from this workload")


def _exact(row: BenchmarkRow) -> EvidenceMatch:
    return EvidenceMatch(
        grade=EvidenceGrade.EXACT,
        confidence=ConfidenceLabel.MEASURED,
        note=f"measured at {row.context_tokens} tokens on {row.hardware_id}",
    )


def _near(row: BenchmarkRow, hardware_id: str, context_tokens: int) -> EvidenceMatch:
    diffs: list[str] = []
    if row.hardware_id != hardware_id:
        diffs.append(f"measured on {row.hardware_id}, you have {hardware_id}")
    if c.context_band(row.context_tokens) != c.context_band(context_tokens):
        diffs.append(
            f"measured at ~{row.context_tokens} tokens, you requested {context_tokens}"
        )
    return EvidenceMatch(
        grade=EvidenceGrade.NEAR,
        confidence=ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK,
        note="; ".join(diffs) or "adjacent measured row",
    )
