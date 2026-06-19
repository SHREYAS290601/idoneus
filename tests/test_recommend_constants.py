"""Lock test for the pinned scoring weights, signal anchors, and Q4 penalty.

Like ``test_constants.py`` for the feasibility math: a weight or penalty cannot drift
without a deliberate edit here and an updated cited basis (Rule_Engine.md §7-8,
CLAUDE.md). Scoring is configurable, not truth — these are the *defaults*.
"""

from idoneus.core.enums import ConfidenceLabel, QualityTier, Quantization, Task
from idoneus.core.recommend import weights as w


def test_default_weights_pinned():
    d = w.DEFAULT_WEIGHTS
    assert d.memory_fit == 0.30
    assert d.benchmark_confidence == 0.25
    assert d.quality == 0.20
    assert d.latency == 0.10
    assert d.runtime_compat == 0.10
    assert d.cost == 0.05
    assert d.uncertainty_penalty == 0.15
    assert d.complexity_penalty == 0.05


def test_positive_weights_sum_to_one():
    d = w.DEFAULT_WEIGHTS
    positives = (
        d.memory_fit
        + d.benchmark_confidence
        + d.quality
        + d.latency
        + d.runtime_compat
        + d.cost
    )
    assert round(positives, 6) == 1.0


def test_memory_fit_anchors_pinned():
    assert w.MEMORY_FIT_FITS_FLOOR == 0.5
    assert w.MEMORY_FIT_BORDERLINE == 0.25
    # A borderline config must never out-anchor a just-fitting one.
    assert w.MEMORY_FIT_BORDERLINE < w.MEMORY_FIT_FITS_FLOOR


def test_quality_tier_scores_pinned_and_ordered():
    assert w.QUALITY_TIER_SCORE == {
        QualityTier.STRONG_CODING: 1.0,
        QualityTier.GOOD_CODING: 0.8,
        QualityTier.GENERAL: 0.6,
    }


def test_benchmark_confidence_scores_pinned_and_ordered():
    s = w.BENCHMARK_CONFIDENCE_SCORE
    assert s == {
        ConfidenceLabel.MEASURED: 1.0,
        ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK: 0.6,
        ConfidenceLabel.ESTIMATED: 0.3,
        ConfidenceLabel.UNKNOWN: 0.0,
    }
    # measured > derived_from_similar > estimated > unknown (Benchmark_Schema §4).
    assert (
        s[ConfidenceLabel.MEASURED]
        > s[ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK]
        > s[ConfidenceLabel.ESTIMATED]
        > s[ConfidenceLabel.UNKNOWN]
    )


def test_q4_penalty_pinned():
    assert w.Q4_CODING_PENALTY == 0.15
    assert w.Q4_PENALIZED_TASKS == frozenset({Task.CODING, Task.REASONING})
    assert w.AGGRESSIVE_4BIT == frozenset(
        {Quantization.AWQ_4BIT, Quantization.GPTQ_4BIT, Quantization.GGUF_Q4}
    )
    # Q5 is the preferred alternative — it must NOT be penalized.
    assert Quantization.GGUF_Q5 not in w.AGGRESSIVE_4BIT


def test_q4_penalty_cannot_override_feasibility_floor():
    # The penalty must stay smaller than the gap it is allowed to influence: it breaks
    # quality ties between quants of one model, never flips a feasibility verdict.
    assert w.Q4_CODING_PENALTY < w.QUALITY_TIER_SCORE[QualityTier.GOOD_CODING]


def test_weights_are_overridable():
    custom = w.ScoringWeights(quality=0.5, memory_fit=0.5, benchmark_confidence=0.0,
                              latency=0.0, runtime_compat=0.0, cost=0.0)
    assert custom.quality == 0.5
    assert custom is not w.DEFAULT_WEIGHTS
