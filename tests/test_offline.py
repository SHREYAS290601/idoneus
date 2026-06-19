"""The curated wedge must resolve with zero network calls (Definition of Done).

We disable socket creation entirely, then run a full feasibility evaluation on a
vendored model + vendored hardware. If anything tried to hit the network, socket
construction would raise and the test would fail.
"""

import socket

import pytest

from idoneus.core.enums import FitStatus, Quantization, Runtime
from idoneus.core.feasibility.engine import evaluate_config


@pytest.fixture
def no_network(monkeypatch):
    def _blocked(*args, **kwargs):  # pragma: no cover - only fires on a violation
        raise AssertionError("network access attempted during offline wedge resolution")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def test_wedge_evaluates_fully_offline(no_network):
    res = evaluate_config(
        "qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384
    )
    assert res.status in {FitStatus.FITS, FitStatus.BORDERLINE}
    assert res.estimate is not None
