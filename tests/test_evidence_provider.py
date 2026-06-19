"""Evidence seam: the honest grade->confidence mapping and the Null provider."""

import pytest

from idoneus.core.enums import ConfidenceLabel, Quantization, Runtime
from idoneus.core.evidence.provider import (
    EvidenceGrade,
    EvidenceMatch,
    EvidenceProvider,
    NullEvidenceProvider,
    none_match,
)


def test_null_provider_returns_estimated_none():
    provider = NullEvidenceProvider()
    match = provider.lookup(
        "qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384
    )
    assert match.grade is EvidenceGrade.NONE
    assert match.confidence is ConfidenceLabel.ESTIMATED


def test_null_provider_satisfies_protocol():
    assert isinstance(NullEvidenceProvider(), EvidenceProvider)


def test_exact_match_is_measured():
    match = EvidenceMatch(
        grade=EvidenceGrade.EXACT, confidence=ConfidenceLabel.MEASURED
    )
    assert match.confidence is ConfidenceLabel.MEASURED


def test_near_match_is_derived_never_measured():
    match = EvidenceMatch(
        grade=EvidenceGrade.NEAR,
        confidence=ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK,
    )
    assert match.confidence is ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK


def test_near_match_cannot_claim_measured():
    # The honesty wall: a near match upgraded to measured is rejected at construction.
    with pytest.raises(ValueError):
        EvidenceMatch(grade=EvidenceGrade.NEAR, confidence=ConfidenceLabel.MEASURED)


def test_none_match_cannot_claim_measured():
    with pytest.raises(ValueError):
        EvidenceMatch(grade=EvidenceGrade.NONE, confidence=ConfidenceLabel.MEASURED)


def test_none_match_helper():
    match = none_match()
    assert match.grade is EvidenceGrade.NONE
    assert match.confidence is ConfidenceLabel.ESTIMATED
    assert "Phase 4" in match.note
