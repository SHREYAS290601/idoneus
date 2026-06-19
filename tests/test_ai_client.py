"""The AI seam: protocol conformance and the offline NullLLMClient default."""

from idoneus.core.ai.client import LLMClient, NullLLMClient


def test_null_client_returns_empty():
    c = NullLLMClient()
    assert c.complete("anything") == ""
    assert c.complete("anything", system="be terse") == ""


def test_null_client_satisfies_protocol():
    assert isinstance(NullLLMClient(), LLMClient)


def test_a_stub_client_can_be_injected():
    class StubClient:
        def complete(self, prompt: str, system: str | None = None) -> str:
            return "stub response"

    assert isinstance(StubClient(), LLMClient)
    assert StubClient().complete("x") == "stub response"
