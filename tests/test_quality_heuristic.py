"""Task-aware quality heuristic: direction + the mandatory honest label."""

from idoneus.core.enums import ConfidenceLabel, Quantization, Task
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.quality import quality_signal

QWEN_14B = "qwen2.5-coder-14b"  # strong-coding


def _q(quant, task):
    return quality_signal(load_model(QWEN_14B), quant, task)


def test_quality_always_labeled_heuristic():
    # Every result carries derived_from_general_observation — never measured (Eval §3).
    for quant in (Quantization.AWQ_4BIT, Quantization.GGUF_Q5, Quantization.FP16):
        for task in (Task.CODING, Task.CHAT):
            assert (
                _q(quant, task).label
                is ConfidenceLabel.DERIVED_FROM_GENERAL_OBSERVATION
            )


def test_coding_penalizes_aggressive_q4_vs_q5():
    # The §8 rule: prefer Q5 over aggressive Q4 for coding.
    coding_q4 = _q(Quantization.AWQ_4BIT, Task.CODING)
    coding_q5 = _q(Quantization.GGUF_Q5, Task.CODING)
    assert coding_q4.score < coding_q5.score
    assert coding_q4.penalized
    assert not coding_q5.penalized


def test_coding_penalizes_q4_relative_to_chat():
    # Same model+quant: coding penalizes Q4 where chat does not (Eval §3 case).
    coding_q4 = _q(Quantization.AWQ_4BIT, Task.CODING)
    chat_q4 = _q(Quantization.AWQ_4BIT, Task.CHAT)
    assert coding_q4.score < chat_q4.score
    assert not chat_q4.penalized


def test_reasoning_also_penalizes_q4():
    assert _q(Quantization.GPTQ_4BIT, Task.REASONING).penalized


def test_gguf_q4_is_aggressive_but_q5_is_not():
    assert _q(Quantization.GGUF_Q4, Task.CODING).penalized
    assert not _q(Quantization.GGUF_Q5, Task.CODING).penalized


def test_tier_ordering_preserved():
    # A stronger-tier model scores at least as high as a weaker one at equal quant/task.
    strong = quality_signal(load_model(QWEN_14B), Quantization.GGUF_Q5, Task.CODING)
    general = quality_signal(load_model("llama-3.1-8b"), Quantization.GGUF_Q5, Task.CODING)
    assert strong.score > general.score
