"""Feasibility engine — orchestrates the deterministic pipeline for one candidate.

    compat filter -> memory estimate -> fit classification

Pure and AI-free. Returns a single ``FitResult`` carrying the verdict, machine-readable
reasons, the component estimate, and a confidence label. ``unknown`` (missing metadata)
and compatibility rejections short-circuit before the math, each with a reason code.
"""

from __future__ import annotations

from ..compat.filter import check_compatibility
from ..enums import ConfidenceLabel, FitStatus, Quantization, ReasonCode, Runtime
from ..hardware.loader import load_hardware
from ..metadata.loader import load_model
from ..schemas import Calibration, FitResult, HardwareProfile, ModelMetadata
from . import constants as c
from .classify import classify_memory
from .memory import estimate_total
from .unified import classify_unified_memory


def evaluate(
    model: ModelMetadata | None,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
    batch_size: int = 1,
    calibration: Calibration | None = None,
) -> FitResult:
    """Evaluate one (model, quant, runtime, hardware, workload) candidate.

    ``model is None`` means metadata could not be resolved -> honest ``unknown``. An
    optional ``calibration`` (Rule_Engine.md §4) sharpens the estimate; it never changes
    the confidence label and is flagged as least reliable at long context.
    """
    if context_tokens <= 0 or batch_size <= 0:
        raise ValueError("context_tokens and batch_size must be positive")

    if model is None:
        return FitResult(
            status=FitStatus.UNKNOWN,
            reason_codes=[ReasonCode.UNKNOWN_MODEL_METADATA],
            available_gib=hardware.memory_capacity_gib,
            confidence=ConfidenceLabel.UNKNOWN,
            notes="no metadata for this model; not guessing",
        )

    if context_tokens > model.max_context_tokens:
        # The model cannot serve this context at all — not a memory verdict.
        return FitResult(
            status=FitStatus.DOES_NOT_FIT,
            reason_codes=[ReasonCode.CONTEXT_EXCEEDS_MODEL_MAX],
            available_gib=hardware.memory_capacity_gib,
            confidence=ConfidenceLabel.ESTIMATED,
            notes=(
                f"requested {context_tokens} tokens exceeds model max "
                f"{model.max_context_tokens}"
            ),
        )

    compat_reasons = check_compatibility(model, quant, runtime, hardware)
    if compat_reasons:
        return FitResult(
            status=FitStatus.DOES_NOT_FIT,
            reason_codes=compat_reasons,
            available_gib=hardware.memory_capacity_gib,
            confidence=ConfidenceLabel.ESTIMATED,
        )

    estimate = estimate_total(
        model, quant, runtime, context_tokens, batch_size, calibration
    )
    if hardware.is_unified_memory:
        result = classify_unified_memory(estimate, hardware.memory_capacity_gib)
    else:
        result = classify_memory(estimate, hardware.memory_capacity_gib)
    if calibration is not None:
        note = _calibration_note(context_tokens)
        # Preserve any note the classifier set rather than overwriting it.
        combined = f"{result.notes}; {note}" if result.notes else note
        result = result.model_copy(update={"notes": combined})
    return result


def _calibration_note(context_tokens: int) -> str:
    note = "estimate calibrated (coarse scalar) for this machine"
    if context_tokens > c.CALIBRATION_LONGCTX_CEILING_TOKENS:
        note += (
            f"; calibration is least reliable beyond "
            f"{c.CALIBRATION_LONGCTX_CEILING_TOKENS} tokens — verify with "
            f"`idoneus benchmark`"
        )
    return note


def evaluate_config(
    model_id: str,
    quant: Quantization,
    runtime: Runtime,
    hardware_id: str,
    context_tokens: int,
    batch_size: int = 1,
) -> FitResult:
    """Resolve ids via the vendored loaders, then evaluate.

    A missing model resolves to ``unknown``; a missing hardware id raises (it is a
    programmer/usage error, not an honest-unknown data outcome).
    """
    hardware = load_hardware(hardware_id)
    if hardware is None:
        raise ValueError(f"unknown hardware_id: {hardware_id!r}")
    model = load_model(model_id)
    return evaluate(model, quant, runtime, hardware, context_tokens, batch_size)
