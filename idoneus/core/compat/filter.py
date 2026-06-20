"""Compatibility filter — drop impossible combinations before any math (Rule_Engine §2).

Pure and deterministic: it reads the authored compatibility table and the candidate's
metadata/hardware and returns a list of machine-readable reason codes. An empty list
means the combination is compatible. Routing is implicit in the table — a quantization
that has no rule under a given runtime yields ``runtime_not_compatible``.
"""

from __future__ import annotations

from ..enums import Quantization, ReasonCode, Runtime
from ..schemas import CompatRule, HardwareProfile, ModelMetadata
from .rules import load_rules


def _find_rule(
    rules: tuple[CompatRule, ...], runtime: Runtime, quant: Quantization
) -> CompatRule | None:
    for rule in rules:
        if rule.runtime == runtime and rule.quantization == quant:
            return rule
    return None


def check_compatibility(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    hardware: HardwareProfile,
) -> list[ReasonCode]:
    """Return reason codes for why this combo is impossible; empty list = compatible.

    Checks, in order:
      1. the model actually ships this quantization (``quant_files``);
      2. the runtime supports this quantization at all (routing);
      3. a GPU-required runtime has CUDA available.
    """
    reasons: list[ReasonCode] = []

    if quant not in model.quant_files:
        reasons.append(ReasonCode.QUANTIZATION_UNAVAILABLE)

    rule = _find_rule(load_rules(), runtime, quant)
    if rule is None:
        reasons.append(ReasonCode.RUNTIME_NOT_COMPATIBLE)
        return reasons  # no rule -> can't evaluate gpu requirement

    if rule.gpu_required and hardware.engine_maturity == "llama_cpp_only":
        reasons.append(ReasonCode.RUNTIME_NOT_COMPATIBLE)

    if rule.gpu_required and not hardware.cuda:
        reasons.append(ReasonCode.GPU_REQUIRED_ABSENT)

    return reasons
