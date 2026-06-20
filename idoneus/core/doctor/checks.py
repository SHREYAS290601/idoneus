"""The five operational risk checks (Rule_Engine.md §6). Pure, deterministic.

Each check re-uses the deterministic ``engine.evaluate`` at a *different* workload than
the recommendation used (minimal context, the requested context, a concurrency batch),
so the risk is genuinely distinct from the headline fit verdict. Nothing here invents a
latency number; ``runtime_mismatch`` is a structural path observation, not a speed claim.
"""

from __future__ import annotations

from ..enums import FitStatus, Quantization, Runtime
from ..feasibility.engine import evaluate
from ..schemas import HardwareProfile, ModelMetadata
from . import constants as dc
from .results import RiskFinding, RiskName, RiskStatus


def _fit_to_status(status: FitStatus) -> RiskStatus:
    if status is FitStatus.FITS:
        return RiskStatus.PASS
    if status is FitStatus.BORDERLINE:
        return RiskStatus.WARN
    return RiskStatus.FAIL  # does_not_fit / unknown


def check_load(
    model: ModelMetadata, quant: Quantization, runtime: Runtime, hardware: HardwareProfile
) -> RiskFinding:
    """Does the model load at all (weights + minimal KV at batch=1)?"""
    fit = evaluate(model, quant, runtime, hardware, dc.DOCTOR_LOAD_MIN_CONTEXT, 1)
    status = _fit_to_status(fit.status)
    if status is RiskStatus.PASS:
        reason = f"loads at batch=1 ({dc.DOCTOR_LOAD_MIN_CONTEXT}-token context)"
        fix = ""
    elif hardware.is_unified_memory:
        reason = "weights + minimal KV do not fit in unified memory at batch=1"
        fix = "use a smaller model or a more aggressive quantization"
    else:
        reason = "weights + minimal KV do not fit in VRAM at batch=1"
        fix = "use a smaller model or a more aggressive quantization"
    return RiskFinding(name=RiskName.LOAD, status=status, reason=reason, fix=fix)


def check_context_oom(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
) -> RiskFinding:
    """Does the KV-cache at the *requested* context consume memory headroom?"""
    fit = evaluate(model, quant, runtime, hardware, context_tokens, 1)
    status = _fit_to_status(fit.status)
    if status is RiskStatus.PASS:
        reason = f"KV-cache at {context_tokens} tokens fits within headroom"
        fix = ""
    elif hardware.is_unified_memory:
        reason = (
            f"KV-cache at {context_tokens} tokens overruns unified-memory headroom"
        )
        fix = "reduce context, or drop to a smaller model"
    else:
        reason = f"KV-cache at {context_tokens} tokens overruns VRAM headroom"
        fix = "reduce context, or drop to a smaller model"
    return RiskFinding(name=RiskName.CONTEXT_OOM, status=status, reason=reason, fix=fix)


def check_concurrency(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
    batch: int = dc.DOCTOR_CONCURRENCY_BATCH,
) -> RiskFinding:
    """Does KV at batch>1 push past the limit (concurrent requests)?"""
    fit = evaluate(model, quant, runtime, hardware, context_tokens, batch)
    status = _fit_to_status(fit.status)
    if status is RiskStatus.PASS:
        reason = f"KV-cache fits at batch={batch} ({context_tokens} tokens)"
        fix = ""
    elif hardware.is_unified_memory:
        reason = (
            f"KV-cache exceeds unified memory at batch={batch} "
            f"({context_tokens} tokens)"
        )
        fix = f"serve at lower concurrency (batch < {batch}) or reduce context"
    else:
        reason = f"KV-cache exceeds VRAM at batch={batch} ({context_tokens} tokens)"
        fix = f"serve at lower concurrency (batch < {batch}) or reduce context"
    return RiskFinding(name=RiskName.CONCURRENCY, status=status, reason=reason, fix=fix)


def check_offload(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
) -> RiskFinding:
    """Will this runtime silently spill to RAM (slow) rather than OOM?"""
    if hardware.is_unified_memory:
        fit = evaluate(model, quant, runtime, hardware, context_tokens, 1)
        if fit.status is FitStatus.FITS:
            return RiskFinding(
                name=RiskName.OFFLOAD,
                status=RiskStatus.PASS,
                reason=(
                    f"{runtime.value} uses the Apple unified-memory pool; "
                    "no discrete VRAM offload path is expected"
                ),
            )
        return RiskFinding(
            name=RiskName.OFFLOAD,
            status=RiskStatus.WARN,
            reason=(
                f"{runtime.value} may page to swap when unified memory is short, "
                "running slower instead of failing cleanly"
            ),
            fix="reduce context / use a smaller quantized model",
        )

    if runtime not in dc.OFFLOAD_RUNTIMES:
        return RiskFinding(
            name=RiskName.OFFLOAD,
            status=RiskStatus.PASS,
            reason=f"{runtime.value} keeps weights on GPU (it OOMs rather than offloads)",
        )
    fit = evaluate(model, quant, runtime, hardware, context_tokens, 1)
    if fit.status is FitStatus.FITS:
        return RiskFinding(
            name=RiskName.OFFLOAD,
            status=RiskStatus.PASS,
            reason=f"{runtime.value} fits in VRAM; no RAM offload expected",
        )
    return RiskFinding(
        name=RiskName.OFFLOAD,
        status=RiskStatus.WARN,
        reason=(
            f"{runtime.value} will spill to system RAM when VRAM is short, running far "
            f"slower instead of failing loudly"
        ),
        fix="reduce context / use a smaller quant, or switch to a GPU-resident runtime",
    )


def check_runtime_mismatch(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
    context_tokens: int,
) -> RiskFinding:
    """Structural: a GGUF/offload path chosen while a GPU-resident path is feasible.

    Not a speed measurement — it flags that a fully-GPU-resident alternative exists.
    """
    gpu_path_available = (
        runtime in dc.OFFLOAD_RUNTIMES
        and hardware.cuda
        and dc.GPU_RESIDENT_QUANT in model.quant_files
    )
    if gpu_path_available:
        alt = evaluate(
            model, dc.GPU_RESIDENT_QUANT, dc.GPU_RESIDENT_RUNTIME, hardware,
            context_tokens, 1,
        )
        if alt.status in (FitStatus.FITS, FitStatus.BORDERLINE):
            return RiskFinding(
                name=RiskName.RUNTIME_MISMATCH,
                status=RiskStatus.WARN,
                reason=(
                    f"{runtime.value} is a CPU-capable/offload-prone path; a fully "
                    f"GPU-resident path "
                    f"({dc.GPU_RESIDENT_QUANT.value} on {dc.GPU_RESIDENT_RUNTIME.value}) "
                    f"is feasible for this model on this GPU"
                ),
                fix=(
                    f"consider {dc.GPU_RESIDENT_QUANT.value} on "
                    f"{dc.GPU_RESIDENT_RUNTIME.value} for a GPU-resident path"
                ),
            )
    return RiskFinding(
        name=RiskName.RUNTIME_MISMATCH,
        status=RiskStatus.PASS,
        reason="runtime path is appropriate for this config + hardware",
    )
