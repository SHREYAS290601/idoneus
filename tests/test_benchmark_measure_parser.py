"""Measurement seam (never fabricates) + measurement->BenchmarkRow parser."""

import pytest

from idoneus.core.benchmark.measure import (
    Measurement,
    MeasurementUnavailable,
    Measurer,
    NullMeasurer,
)
from idoneus.core.benchmark.parser import to_benchmark_row
from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.enums import ConfidenceLabel, DataSource, Quantization, Runtime


def test_null_measurer_refuses_to_fabricate():
    m = NullMeasurer()
    assert isinstance(m, Measurer)
    with pytest.raises(MeasurementUnavailable):
        m.measure("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM,
                  "rtx_4090", 16384, 512)


def test_parser_builds_measured_row():
    meas = Measurement(ttft_ms=820.0, tokens_per_sec=41.5, peak_vram_gb=17.6,
                       peak_ram_gb=12.4)
    row = to_benchmark_row(
        meas,
        model_id="qwen2.5-coder-14b",
        quant=Quantization.AWQ_4BIT,
        runtime=Runtime.VLLM,
        hardware_id="rtx_4090",
        context_tokens=4096,
        output_tokens=256,
        runtime_version="0.5.0",
        measured_at="2026-06-19T12:00:00Z",
    )
    assert row.source is DataSource.LOCAL_BENCHMARK
    assert row.confidence is ConfidenceLabel.MEASURED
    assert row.peak_vram_gb == 17.6
    assert row.runtime_version == "0.5.0"
    assert row.measured_at == "2026-06-19T12:00:00Z"


def test_parser_defaults_measured_at_to_now():
    row = to_benchmark_row(
        Measurement(peak_vram_gb=10.0),
        model_id="llama-3.1-8b",
        quant=Quantization.GGUF_Q4,
        runtime=Runtime.OLLAMA,
        hardware_id="rtx_3060",
        context_tokens=4096,
        output_tokens=256,
    )
    assert row.measured_at  # ISO timestamp populated


def test_parsed_row_persists_and_retrieves(tmp_path):
    row = to_benchmark_row(
        Measurement(peak_vram_gb=17.6),
        model_id="qwen2.5-coder-14b",
        quant=Quantization.AWQ_4BIT,
        runtime=Runtime.VLLM,
        hardware_id="rtx_4090",
        context_tokens=4096,
        output_tokens=256,
    )
    with BenchmarkStore(db_path=tmp_path / "idoneus.sqlite") as store:
        store.append_benchmark(row)
        got = store.benchmarks_for("qwen2.5-coder-14b", "AWQ-4bit", "vLLM")
        assert len(got) == 1
        assert got[0].peak_vram_gb == 17.6
