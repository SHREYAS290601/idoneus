"""Candidate generation over the wedge (Rule_Engine.md §1, Architecture.md §12).

Expands the curated wedge into ``(model x quant x runtime)`` candidates, runs each
through the existing deterministic ``engine.evaluate`` (untouched), and partitions the
results into rankable winners vs reasoned rejections.

Generation enumerates only *routed* pairs — a ``(runtime, quant)`` that has an authored
compatibility rule (Data_Model §6.3). This is how routing happens (GGUF -> llama.cpp /
Ollama; AWQ/GPTQ -> vLLM) and keeps the rejection list to genuine feasibility/hardware
failures rather than combinatorial noise (e.g. GGUF-on-vLLM). Pure: no print/AI/network.
"""

from __future__ import annotations

from ..compat.rules import load_rules
from ..constraints.models import RecommendationConstraints
from ..enums import Quantization, Runtime
from ..feasibility.engine import evaluate
from ..metadata.loader import list_models, load_model
from ..schemas import Calibration, HardwareProfile, ModelMetadata
from .results import Candidate, CandidatePool


def _runtimes_for_quant(quant: Quantization) -> list[Runtime]:
    """Authored runtimes that support ``quant`` (routing via the compat table)."""
    return [rule.runtime for rule in load_rules() if rule.quantization == quant]


def _wedge_models(model_family: str | None) -> list[ModelMetadata]:
    """All vendored wedge models, optionally filtered to one family (case-insensitive)."""
    from ..wedge.loader import wedge_model_ids

    allowed = wedge_model_ids()
    models: list[ModelMetadata] = []
    for model_id in list_models():
        if model_id not in allowed:
            continue
        model = load_model(model_id)
        if model is None:  # pragma: no cover - wedge ids always resolve when validated
            continue
        if model_family is not None and model.family.lower() != model_family.lower():
            continue
        models.append(model)
    return models


def generate_candidates(
    constraints: RecommendationConstraints,
    hardware: HardwareProfile,
    calibration: Calibration | None = None,
) -> CandidatePool:
    """Build and evaluate every routed candidate for the constraints + hardware.

    Returns winners (fits/borderline) and rejections (does_not_fit/unknown), each
    rejection carrying the reason codes from its ``FitResult``. An optional
    ``calibration`` sharpens every estimate (Rule_Engine.md §4).
    """
    feasible: list[Candidate] = []
    rejected: list[Candidate] = []

    for model in _wedge_models(constraints.model_family):
        for quant in model.quant_files:
            for runtime in _runtimes_for_quant(quant):
                fit = evaluate(
                    model,
                    quant,
                    runtime,
                    hardware,
                    constraints.context_tokens,
                    constraints.batch_size,
                    calibration,
                )
                candidate = Candidate(
                    model=model,
                    quant=quant,
                    runtime=runtime,
                    hardware_id=hardware.hardware_id,
                    context_tokens=constraints.context_tokens,
                    batch_size=constraints.batch_size,
                    fit=fit,
                )
                (feasible if candidate.is_feasible else rejected).append(candidate)

    return CandidatePool(feasible=feasible, rejected=rejected)
