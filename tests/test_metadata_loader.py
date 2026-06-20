"""Vendored model metadata loads and validates, fully offline.

Architecture numbers are pinned here so an accidental edit to a YAML is caught — they
are copied facts from each model's config.json, not free to drift.
"""

from idoneus.core.enums import DataSource, Quantization
from idoneus.core.metadata.loader import list_models, load_model
from idoneus.core.wedge.loader import wedge_model_ids

# (layers, hidden_size, attention_heads, kv_heads, max_context, params_b, head_dim)
EXPECTED = {
    "qwen2.5-0.5b-instruct": (24, 896, 14, 2, 32768, 0.5, 64),
    "qwen2.5-1.5b-instruct": (28, 1536, 12, 2, 32768, 1.5, 128),
    "qwen2.5-3b-instruct": (36, 2048, 16, 2, 32768, 3, 128),
    "qwen2.5-7b-instruct": (28, 3584, 28, 4, 32768, 7, 128),
    "qwen2.5-14b-instruct": (48, 5120, 40, 8, 32768, 14, 128),
    "qwen2.5-32b-instruct": (64, 5120, 40, 8, 32768, 32, 128),
    "qwen2.5-math-1.5b-instruct": (28, 1536, 12, 2, 4096, 1.5, 128),
    "qwen2.5-math-7b-instruct": (28, 3584, 28, 4, 4096, 7, 128),
    "qwen2.5-coder-0.5b": (24, 896, 14, 2, 32768, 0.5, 64),
    "qwen2.5-coder-1.5b": (28, 1536, 12, 2, 32768, 1.5, 128),
    "qwen2.5-coder-3b": (36, 2048, 16, 2, 32768, 3, 128),
    "qwen2.5-coder-7b": (28, 3584, 28, 4, 32768, 7, 128),
    "qwen2.5-coder-14b": (48, 5120, 40, 8, 32768, 14, 128),
    "qwen2.5-coder-32b": (64, 5120, 40, 8, 32768, 32, 128),
    "qwen3-0.6b": (28, 1024, 16, 8, 40960, 0.6, 128),
    "qwen3-1.7b": (28, 2048, 16, 8, 40960, 1.7, 128),
    "qwen3-4b": (36, 2560, 32, 8, 40960, 4, 128),
    "qwen3-8b": (36, 4096, 32, 8, 40960, 8, 128),
    "qwen3-14b": (40, 5120, 40, 8, 40960, 14, 128),
    "qwen3-32b": (64, 5120, 64, 8, 40960, 32, 128),
    "deepseek-r1-distill-qwen-7b": (28, 3584, 28, 4, 131072, 7, 128),
    "deepseek-r1-distill-qwen-14b": (48, 5120, 40, 8, 131072, 14, 128),
    "deepseek-r1-distill-llama-8b": (32, 4096, 32, 8, 131072, 8, 128),
    "llama-3.1-8b": (32, 4096, 32, 8, 131072, 8, 128),
    "llama-3.2-3b-instruct": (28, 3072, 24, 8, 131072, 3, 128),
    "codellama-7b-instruct": (32, 4096, 32, 32, 16384, 7, 128),
    "codellama-13b-instruct": (40, 5120, 40, 40, 16384, 13, 128),
    "mistral-7b-instruct-v0.3": (32, 4096, 32, 8, 32768, 7, 128),
    "mistral-nemo-instruct-2407": (40, 5120, 32, 8, 131072, 12, 128),
    "mathstral-7b-v0.1": (32, 4096, 32, 8, 32768, 7, 128),
    "codestral-22b-v0.1": (56, 6144, 48, 8, 32768, 22, 128),
    "mistral-small-24b-instruct-2501": (40, 5120, 32, 8, 32768, 24, 128),
    "glm-4-9b-chat": (40, 4096, 32, 2, 131072, 9, 128),
    "glm-4-9b-chat-1m": (40, 4096, 32, 4, 1048576, 9, 128),
    "glm-z1-9b-0414": (40, 4096, 32, 2, 32768, 9, 128),
    "codegeex4-all-9b": (40, 4096, 32, 2, 131072, 9, 128),
}


def test_wedge_models_are_vendored():
    assert set(list_models()) == set(wedge_model_ids())
    assert set(EXPECTED).issubset(wedge_model_ids())


def test_architecture_numbers_pinned():
    for model_id, (layers, hidden, heads, kv, ctx, params, head_dim) in EXPECTED.items():
        m = load_model(model_id)
        assert m is not None, model_id
        assert (m.layers, m.hidden_size, m.num_attention_heads) == (layers, hidden, heads)
        assert (m.num_key_value_heads, m.max_context_tokens) == (kv, ctx)
        assert m.params_billion == params
        assert m.head_dim == head_dim
        assert m.source is DataSource.VENDORED
        assert m.revision is None


def test_all_models_offer_fp16_and_quantized_files():
    for model_id in EXPECTED:
        qf = load_model(model_id).quant_files
        assert Quantization.FP16 in qf
        assert any(
            q in qf
            for q in (
                Quantization.AWQ_4BIT,
                Quantization.GPTQ_4BIT,
                Quantization.GGUF_Q4,
            )
        )


def test_unknown_model_returns_none():
    assert load_model("mixtral-8x7b") is None
