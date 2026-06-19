"""Append-only SQLite store: round-trips, append-only semantics, cache-dir guard."""

import pytest

from idoneus import paths
from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.enums import ConfidenceLabel, DataSource, Quantization, Runtime
from idoneus.core.schemas import BenchmarkRow, Calibration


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


def test_append_and_read_benchmark_roundtrip(store):
    store.append_benchmark(_row())
    rows = store.benchmarks_for("qwen2.5-coder-14b", "AWQ-4bit", "vLLM")
    assert len(rows) == 1
    assert rows[0].peak_vram_gb == 20.3
    assert rows[0].quantization is Quantization.AWQ_4BIT
    assert rows[0].source is DataSource.LOCAL_BENCHMARK
    assert rows[0].confidence is ConfidenceLabel.MEASURED


def test_append_is_append_only_never_overwrites(store):
    store.append_benchmark(_row(peak_vram_gb=20.0))
    store.append_benchmark(_row(peak_vram_gb=21.0))  # same identity, new run
    rows = store.benchmarks_for("qwen2.5-coder-14b", "AWQ-4bit", "vLLM")
    assert len(rows) == 2
    assert {r.peak_vram_gb for r in rows} == {20.0, 21.0}


def test_benchmarks_for_hardware(store):
    store.append_benchmark(_row())
    store.append_benchmark(_row(model_id="llama-3.1-8b", quantization=Quantization.GGUF_Q4,
                                runtime=Runtime.OLLAMA))
    assert len(store.benchmarks_for_hardware("rtx_4090")) == 2
    assert store.benchmarks_for_hardware("rtx_3060") == []


def test_calibration_roundtrip_latest_wins(store):
    store.append_calibration(
        Calibration(hardware_id="rtx_4090", correction_factor=1.10, n_samples=2,
                    learned_at="2026-06-19T12:00:00Z")
    )
    store.append_calibration(
        Calibration(hardware_id="rtx_4090", correction_factor=1.12, n_samples=3,
                    learned_at="2026-06-19T13:00:00Z")
    )
    latest = store.latest_calibration("rtx_4090")
    assert latest is not None
    assert latest.correction_factor == 1.12
    assert latest.scope == "coarse_scalar"
    assert store.latest_calibration("rtx_3060") is None


def test_persists_across_connections(tmp_path):
    db = tmp_path / "idoneus.sqlite"
    with BenchmarkStore(db_path=db) as s:
        s.append_benchmark(_row())
    with BenchmarkStore(db_path=db) as s2:
        assert len(s2.benchmarks_for("qwen2.5-coder-14b", "AWQ-4bit", "vLLM")) == 1


def test_refuses_cache_dir_path():
    # The measured store must never live under the disposable cache dir.
    bad = paths.cache_dir() / "models" / "idoneus.sqlite"
    with pytest.raises(ValueError):
        BenchmarkStore(db_path=bad)
