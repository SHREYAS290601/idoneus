"""The flag-validated constraint object: typed, frozen, no guessed defaults."""

import pytest
from pydantic import ValidationError

from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.enums import Deployment, Task


def test_minimal_constraints_defaults():
    c = RecommendationConstraints(task=Task.CODING, context_tokens=16384)
    assert c.task is Task.CODING
    assert c.output_tokens == 256
    assert c.batch_size == 1
    assert c.deployment is Deployment.LOCAL
    # Unstated constraints stay None — never guessed (Agents.md §3.1).
    assert c.latency_target_s is None
    assert c.model_family is None


def test_full_constraints():
    c = RecommendationConstraints(
        task=Task.CODING,
        context_tokens=16000,
        output_tokens=512,
        latency_target_s=10.0,
        model_family="qwen",
        batch_size=2,
    )
    assert c.latency_target_s == 10.0
    assert c.model_family == "qwen"
    assert c.batch_size == 2


def test_context_must_be_positive():
    with pytest.raises(ValidationError):
        RecommendationConstraints(task=Task.CHAT, context_tokens=0)


def test_latency_target_must_be_positive():
    with pytest.raises(ValidationError):
        RecommendationConstraints(
            task=Task.CHAT, context_tokens=4096, latency_target_s=0
        )


def test_unknown_flag_rejected():
    # extra="forbid": a typo'd flag is a usage error, not silently ignored.
    with pytest.raises(ValidationError):
        RecommendationConstraints(task=Task.CHAT, context_tokens=4096, gpu="rtx_4090")


def test_invalid_task_rejected():
    with pytest.raises(ValidationError):
        RecommendationConstraints(task="translation", context_tokens=4096)


def test_frozen():
    c = RecommendationConstraints(task=Task.CODING, context_tokens=4096)
    with pytest.raises(ValidationError):
        c.context_tokens = 8192
