"""Applying a coarse calibration scalar: sharper point, tighter band, long-ctx flag."""

from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility import constants as c
from idoneus.core.feasibility.engine import evaluate
from idoneus.core.feasibility.memory import estimate_total
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.schemas import Calibration

MODEL = load_model("qwen2.5-coder-14b")
HW = load_hardware("rtx_4090")


def _cal(factor: float) -> Calibration:
    return Calibration(
        hardware_id="rtx_4090", correction_factor=factor, n_samples=3,
        learned_at="2026-06-19T12:00:00Z",
    )


def test_uncalibrated_estimate_unchanged_by_default():
    est = estimate_total(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, 4096)
    assert est.calibration_factor is None
    # Band uses the uncalibrated modeling error.
    assert round(est.high_gib / est.point_gib, 6) == round(1 + c.MODELING_ERROR, 6)


def test_calibration_scales_point_estimate():
    raw = estimate_total(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, 4096)
    cal = estimate_total(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, 4096,
                         calibration=_cal(1.12))
    assert cal.calibration_factor == 1.12
    assert abs(cal.point_gib - raw.point_gib * 1.12) < 1e-6
    # Components still sum to the point (uniform scaling keeps the breakdown consistent).
    summed = (cal.weights_gib + cal.kv_cache_gib + cal.runtime_overhead_gib
              + cal.activation_gib)
    assert abs(summed - cal.point_gib) < 1e-6


def test_calibrated_band_is_tighter_in_distribution():
    cal = estimate_total(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, 4096,
                         calibration=_cal(1.10))
    ratio = cal.high_gib / cal.point_gib
    assert round(ratio, 6) == round(1 + c.CALIBRATED_MODELING_ERROR, 6)


def test_long_context_keeps_wide_band_and_flags_it():
    # Beyond the ceiling the coarse scalar is least reliable -> wide band kept + note.
    long_ctx = c.CALIBRATION_LONGCTX_CEILING_TOKENS * 2
    cal = estimate_total(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, long_ctx,
                         calibration=_cal(1.10))
    ratio = cal.high_gib / cal.point_gib
    assert round(ratio, 6) == round(1 + c.MODELING_ERROR, 6)  # NOT tightened
    res = evaluate(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, HW, long_ctx,
                   calibration=_cal(1.10))
    assert "least reliable" in res.notes


def test_calibration_note_present_but_label_unchanged():
    res = evaluate(MODEL, Quantization.AWQ_4BIT, Runtime.VLLM, HW, 4096,
                   calibration=_cal(1.10))
    assert "calibrated" in res.notes
    # Calibration sharpens the number; it does NOT make the claim 'measured'.
    assert res.confidence.value == "estimated"
