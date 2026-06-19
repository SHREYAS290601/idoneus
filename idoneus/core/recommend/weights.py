"""Pinned scoring weights, signal anchors, and the Q4 quality penalty (Rule_Engine §7-8).

Scoring is **configurable, not mathematical truth** (Rule_Engine.md §7). The defaults
below are tuned for the consumer-GPU coding wedge and are *user-overridable* — but they
are not "looks-right" numbers: each carries a cited basis and is locked by
``tests/test_recommend_constants.py``. Changing one requires editing that test and the
basis, exactly as for the feasibility constants (CLAUDE.md).

Three terms are pinned but **inert** in the MVP, by design, and documented as such:

- ``latency``: there is no benchmark store this phase, so latency is never a measured
  claim (Rule_Engine.md §5, Agents.md §2). Its signal is 0.0 for every candidate; the
  weight exists so Phase 4 can light it up without reshaping the formula.
- ``cost``: local inference has ~zero marginal cost, so the cost signal is 0.0 for all
  local candidates (decided for this milestone). The weight is retained for later.
- ``complexity_penalty``: a defensible per-runtime complexity score needs evidence we
  do not have yet, so the signal is 0.0 rather than fabricated.

With the Null evidence provider, ``benchmark_confidence`` and ``uncertainty_penalty``
are also uniform across winners (all ``estimated``), so today ranking is driven by
``memory_fit`` (headroom) and the labeled ``quality`` heuristic. Phase 4 evidence makes
the confidence terms differentiate automatically.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..enums import ConfidenceLabel, QualityTier, Quantization, Task


class ScoringWeights(BaseModel):
    """Weights for the Rule_Engine §7 weighted sum. Positives sum to 1.0 by default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Positive terms.
    memory_fit: float = Field(default=0.30, ge=0)
    benchmark_confidence: float = Field(default=0.25, ge=0)
    quality: float = Field(default=0.20, ge=0)
    latency: float = Field(default=0.10, ge=0)
    runtime_compat: float = Field(default=0.10, ge=0)
    cost: float = Field(default=0.05, ge=0)
    # Penalty terms (subtracted).
    uncertainty_penalty: float = Field(default=0.15, ge=0)
    complexity_penalty: float = Field(default=0.05, ge=0)


#: The pinned defaults (basis above). Constructed once; the engine uses this unless a
#: caller passes its own ``ScoringWeights``.
DEFAULT_WEIGHTS = ScoringWeights()

# --------------------------------------------------------------------------- #
# Signal anchors — each raw signal is normalized to [0, 1] so the weights are
# interpretable. These are pinned for the same reason the weights are.
# --------------------------------------------------------------------------- #

#: memory_fit signal. A `fits` verdict scores by VRAM headroom fraction on top of a
#: floor; a `borderline` verdict scores at a fixed low anchor (it only just survives).
MEMORY_FIT_FITS_FLOOR: float = 0.5
MEMORY_FIT_BORDERLINE: float = 0.25

#: Base quality by curated tier (Data_Model §6.1 quality_tier). Coding-capability
#: ranking of the wedge tiers; a recommendation prior, not a measured score.
QUALITY_TIER_SCORE: dict[QualityTier, float] = {
    QualityTier.STRONG_CODING: 1.0,
    QualityTier.GOOD_CODING: 0.8,
    QualityTier.GENERAL: 0.6,
}

#: benchmark_confidence signal by claim label (Benchmark_Schema §3-4): measured beats
#: a near match beats a rules-only estimate beats unknown.
BENCHMARK_CONFIDENCE_SCORE: dict[ConfidenceLabel, float] = {
    ConfidenceLabel.MEASURED: 1.0,
    ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK: 0.6,
    ConfidenceLabel.ESTIMATED: 0.3,
    ConfidenceLabel.UNKNOWN: 0.0,
}

# --------------------------------------------------------------------------- #
# Task-aware quality heuristic (Rule_Engine.md §8). MVP rule:
#   coding / reasoning  -> prefer Q5 / AWQ over aggressive Q4 when memory allows.
# This is labeled `derived_from_general_observation` until real coding/reasoning evals
# exist (Evaluation.md §4); it is evaluated for DIRECTION, not accuracy. The magnitude
# below is a deliberate placeholder: large enough to rank Q5 above aggressive Q4 of the
# same model, small enough never to override a feasibility verdict.
# --------------------------------------------------------------------------- #

#: Quality penalty subtracted from a candidate's tier score when an aggressive 4-bit
#: quant is used for a task where it tends to hurt. Basis: general observation that
#: ~4-bit weight quant shows small but consistent degradation on code/reasoning vs
#: ~5-bit/8-bit; not a measured magnitude (Architecture.md §12, Rule_Engine.md §8).
Q4_CODING_PENALTY: float = 0.15

#: Tasks for which the Q4 penalty applies.
Q4_PENALIZED_TASKS: frozenset[Task] = frozenset({Task.CODING, Task.REASONING})

#: Quantizations treated as "aggressive 4-bit" for the heuristic. Q5/INT8/FP16 are not
#: penalized — Q5 is precisely the preferred alternative the rule points toward.
AGGRESSIVE_4BIT: frozenset[Quantization] = frozenset(
    {Quantization.AWQ_4BIT, Quantization.GPTQ_4BIT, Quantization.GGUF_Q4}
)
