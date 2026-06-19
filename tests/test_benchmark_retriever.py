"""Evidence retrieval grading: exact->measured, near->derived, none->estimated."""

import pytest

from idoneus.core.benchmark.retriever import SqliteEvidenceProvider
from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.enums import ConfidenceLabel, Quantization, Runtime
from idoneus.core.evidence.provider import EvidenceGrade, EvidenceProvider
from idoneus.core.schemas import BenchmarkRow


def _row(**kw) -> BenchmarkRow:
    base = dict(
        model_id="qwen2.5-coder-14b",
        quantization=Quantization.AWQ_4BIT,
        runtime=Runtime.VLLM,
        hardware_id="rtx_4090",
        context_tokens=16384,
        output_tokens=512,
        peak_vram_gb=20.3,
        measured_at="2026-06-19T12:00:00Z",
    )
    base.update(kw)
    return BenchmarkRow(**base)


@pytest.fixture
def store(tmp_path):
    s = BenchmarkStore(db_path=tmp_path / "idoneus.sqlite")
    yield s
    s.close()


def test_provider_satisfies_protocol(store):
    assert isinstance(SqliteEvidenceProvider(store), EvidenceProvider)


def test_no_rows_is_none_estimated(store):
    p = SqliteEvidenceProvider(store)
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384)
    assert m.grade is EvidenceGrade.NONE
    assert m.confidence is ConfidenceLabel.ESTIMATED


def test_exact_match_is_measured(store):
    store.append_benchmark(_row(context_tokens=16384, hardware_id="rtx_4090"))
    p = SqliteEvidenceProvider(store)
    # 15000 falls in the same <=16k band as the stored 16384 row.
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 15000)
    assert m.grade is EvidenceGrade.EXACT
    assert m.confidence is ConfidenceLabel.MEASURED


def test_different_hardware_is_near_derived(store):
    store.append_benchmark(_row(hardware_id="rtx_3090"))
    p = SqliteEvidenceProvider(store)
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384)
    assert m.grade is EvidenceGrade.NEAR
    assert m.confidence is ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK
    assert "rtx_3090" in m.note and "rtx_4090" in m.note


def test_adjacent_band_same_hardware_is_near(store):
    # stored at 8k (<=8192 band); request 16k (<=16384 band) -> adjacent.
    store.append_benchmark(_row(context_tokens=8000))
    p = SqliteEvidenceProvider(store)
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384)
    assert m.grade is EvidenceGrade.NEAR
    assert m.confidence is ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK


def test_far_band_is_none(store):
    # stored at 4k; request 32k -> two bands away -> not comparable.
    store.append_benchmark(_row(context_tokens=4000))
    p = SqliteEvidenceProvider(store)
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 32768)
    assert m.grade is EvidenceGrade.NONE


def test_exact_beats_near_when_both_present(store):
    store.append_benchmark(_row(hardware_id="rtx_3090"))          # near
    store.append_benchmark(_row(hardware_id="rtx_4090"))          # exact
    p = SqliteEvidenceProvider(store)
    m = p.lookup("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384)
    assert m.grade is EvidenceGrade.EXACT


def test_different_model_is_not_matched(store):
    store.append_benchmark(_row())
    p = SqliteEvidenceProvider(store)
    m = p.lookup("llama-3.1-8b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384)
    assert m.grade is EvidenceGrade.NONE


def test_measured_row_upgrades_and_lifts_config_in_recommend(store):
    # End-to-end (Eval §3): with a real measured row, recommend marks that config
    # measured and ranks it first — the Phase-3 seam paying off with no engine change.
    from idoneus.core.constraints.models import RecommendationConstraints
    from idoneus.core.enums import Task
    from idoneus.core.hardware.loader import load_hardware
    from idoneus.core.recommend.engine import recommend

    constraints = RecommendationConstraints(task=Task.CODING, context_tokens=16384)
    hw = load_hardware("rtx_4090")

    baseline = recommend(constraints, hw)  # NullEvidenceProvider default -> all estimated
    assert all(s.benchmark_confidence is ConfidenceLabel.ESTIMATED for s in baseline.top)

    store.append_benchmark(_row(context_tokens=16384, hardware_id="rtx_4090"))
    boosted = recommend(constraints, hw, evidence_provider=SqliteEvidenceProvider(store))

    top = boosted.top[0]
    assert (top.model_id, top.quant, top.runtime) == (
        "qwen2.5-coder-14b",
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
    )
    assert top.benchmark_confidence is ConfidenceLabel.MEASURED
