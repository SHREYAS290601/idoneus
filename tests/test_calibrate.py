"""Calibrate: derive a coarse scalar from measured rows; reduce held-out error."""

import pytest

from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.calibrate.engine import CalibrationError, calibrate, derive_calibration
from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility.memory import estimate_total
from idoneus.core.metadata.loader import load_model
from idoneus.core.schemas import BenchmarkRow

TRUE_FACTOR = 1.15  # this synthetic machine runs 15% over theoretical VRAM


def _raw_point(model_id, quant, runtime, ctx):
    return estimate_total(load_model(model_id), quant, runtime, ctx).point_gib


def _measured_row(model_id, quant, runtime, ctx, factor=TRUE_FACTOR):
    # Synthesize a measured peak as raw_estimate * factor (no GPU needed, fully offline).
    peak = _raw_point(model_id, quant, runtime, ctx) * factor
    return BenchmarkRow(
        model_id=model_id, quantization=quant, runtime=runtime, hardware_id="rtx_4090",
        context_tokens=ctx, output_tokens=256, peak_vram_gb=peak,
        measured_at="2026-06-19T12:00:00Z",
    )


@pytest.fixture
def store(tmp_path):
    s = BenchmarkStore(db_path=tmp_path / "idoneus.sqlite")
    yield s
    s.close()


def test_derive_recovers_the_true_factor():
    rows = [
        _measured_row("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096),
        _measured_row("deepseek-r1-distill-qwen-7b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096),
    ]
    cal = derive_calibration(rows, "rtx_4090")
    assert abs(cal.correction_factor - TRUE_FACTOR) < 1e-6
    assert cal.scope == "coarse_scalar"
    assert cal.n_samples == 2


def test_calibrate_reduces_error_on_held_out_config():
    # Eval §3: calibrate reduces estimate error on a held-out config on the same machine.
    train = [
        _measured_row("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096),
        _measured_row("deepseek-r1-distill-qwen-7b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096),
    ]
    cal = derive_calibration(train, "rtx_4090")

    # Held-out config NOT in the training set; its true peak follows the same machine bias.
    held_id, held_q, held_rt, held_ctx = "llama-3.1-8b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096
    raw = estimate_total(load_model(held_id), held_q, held_rt, held_ctx)
    measured_peak = raw.point_gib * TRUE_FACTOR
    calibrated = estimate_total(load_model(held_id), held_q, held_rt, held_ctx, calibration=cal)

    raw_error = abs(raw.point_gib - measured_peak)
    cal_error = abs(calibrated.point_gib - measured_peak)
    assert cal_error < raw_error


def test_calibrate_persists_to_store(store):
    store.append_benchmark(
        _measured_row("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096)
    )
    cal = calibrate(store, "rtx_4090")
    latest = store.latest_calibration("rtx_4090")
    assert latest is not None
    assert abs(latest.correction_factor - cal.correction_factor) < 1e-9


def test_no_measured_rows_raises():
    with pytest.raises(CalibrationError):
        derive_calibration([], "rtx_4090")


def test_rows_without_peak_or_uncurated_model_are_skipped():
    rows = [
        # no peak_vram -> skipped
        BenchmarkRow(model_id="qwen2.5-coder-14b", quantization=Quantization.AWQ_4BIT,
                     runtime=Runtime.VLLM, hardware_id="rtx_4090", context_tokens=4096,
                     output_tokens=256, measured_at="2026-06-19T12:00:00Z"),
        # uncurated model -> skipped
        BenchmarkRow(model_id="mixtral-8x7b", quantization=Quantization.AWQ_4BIT,
                     runtime=Runtime.VLLM, hardware_id="rtx_4090", context_tokens=4096,
                     output_tokens=256, peak_vram_gb=30.0,
                     measured_at="2026-06-19T12:00:00Z"),
        # usable
        _measured_row("qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, 4096),
    ]
    cal = derive_calibration(rows, "rtx_4090")
    assert cal.n_samples == 1
