"""`doctor` orchestration — run all risk checks for one chosen config (Rule_Engine §6).

Pure and AI-free. ``diagnose`` runs the five checks and returns a ``DoctorResult`` whose
``blocking`` flag is representable as CLI exit 2 (wired in Phase 6). Operational risk is
kept distinct from the recommendation's fit verdict by re-evaluating at probe workloads.
"""

from __future__ import annotations

from ..enums import Quantization, Runtime
from ..schemas import HardwareProfile, ModelMetadata
from . import constants as dc
from .checks import (
    check_concurrency,
    check_context_oom,
    check_load,
    check_offload,
    check_runtime_mismatch,
)
from .results import DoctorResult


def diagnose(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
    concurrency_batch: int = dc.DOCTOR_CONCURRENCY_BATCH,
) -> DoctorResult:
    """Diagnose operational risks for a chosen config at the requested workload."""
    findings = [
        check_load(model, quant, runtime, hardware),
        check_context_oom(model, quant, runtime, hardware, context_tokens),
        check_concurrency(model, quant, runtime, hardware, context_tokens, concurrency_batch),
        check_offload(model, quant, runtime, hardware, context_tokens),
        check_runtime_mismatch(model, quant, runtime, hardware, context_tokens),
    ]
    return DoctorResult(findings=findings)
