"""Task-aware quality heuristic (Rule_Engine.md §8, Architecture.md §12).

A recommendation *heuristic*, not a measured quality predictor. The MVP rule:

    coding / reasoning  -> prefer Q5 / AWQ over aggressive Q4 when memory allows
    chat / summarizing  -> Q4 acceptable when memory or latency is tight

The score is a curated-tier prior minus a task-conditional penalty for aggressive
4-bit. Every value returned carries ``ConfidenceLabel.DERIVED_FROM_GENERAL_OBSERVATION``
— the auditor exists to catch an unlabeled "Q4 hurts coding" claim (Architecture §15).
This stays a heuristic until real coding/reasoning evals upgrade it (Evaluation.md §4);
it is evaluated for DIRECTION, not magnitude. Pure: no print, no AI, no network.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ..enums import ConfidenceLabel, Quantization, Task
from ..schemas import ModelMetadata
from . import weights as w


class QualitySignal(BaseModel):
    """A quality score in [0, 1] with its honest label and a plain-language reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float
    label: ConfidenceLabel = ConfidenceLabel.DERIVED_FROM_GENERAL_OBSERVATION
    penalized: bool = False
    reason: str = ""


def quality_signal(model: ModelMetadata, quant: Quantization, task: Task) -> QualitySignal:
    """Heuristic quality score for ``(model, quant)`` under ``task``.

    Tier prior (strong/good/general coding) minus the Q4 penalty when an aggressive
    4-bit quant meets a quality-sensitive task. Q5/INT8/FP16 are never penalized.
    """
    base = w.QUALITY_TIER_SCORE[model.quality_tier]

    penalize = task in w.Q4_PENALIZED_TASKS and quant in w.AGGRESSIVE_4BIT
    if penalize:
        score = max(0.0, base - w.Q4_CODING_PENALTY)
        reason = (
            f"aggressive 4-bit ({quant.value}) tends to degrade {task.value} quality; "
            f"prefer Q5/AWQ when memory allows (heuristic)"
        )
    else:
        score = base
        reason = f"{model.quality_tier.value} tier prior for {task.value}"

    return QualitySignal(
        score=score,
        label=ConfidenceLabel.DERIVED_FROM_GENERAL_OBSERVATION,
        penalized=penalize,
        reason=reason,
    )
