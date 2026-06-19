"""Vendored model metadata loads and validates, fully offline.

Architecture numbers are pinned here so an accidental edit to a YAML is caught — they
are copied facts from each model's config.json, not free to drift.
"""

from idoneus.core.enums import DataSource, Quantization
from idoneus.core.metadata.loader import list_models, load_model

# (layers, hidden_size, num_attention_heads, num_key_value_heads, max_context, params_b)
EXPECTED = {
    "qwen2.5-coder-7b": (28, 3584, 28, 4, 32768, 7),
    "qwen2.5-coder-14b": (48, 5120, 40, 8, 32768, 14),
    "qwen2.5-coder-32b": (64, 5120, 40, 8, 32768, 32),
    "deepseek-r1-distill-qwen-7b": (28, 3584, 28, 4, 131072, 7),
    "deepseek-r1-distill-qwen-14b": (48, 5120, 40, 8, 131072, 14),
    "llama-3.1-8b": (32, 4096, 32, 8, 131072, 8),
}


def test_wedge_models_are_vendored():
    assert set(list_models()) == set(EXPECTED)


def test_architecture_numbers_pinned():
    for model_id, (layers, hidden, heads, kv, ctx, params) in EXPECTED.items():
        m = load_model(model_id)
        assert m is not None, model_id
        assert (m.layers, m.hidden_size, m.num_attention_heads) == (layers, hidden, heads)
        assert (m.num_key_value_heads, m.max_context_tokens) == (kv, ctx)
        assert m.params_billion == params
        assert m.head_dim == 128  # every wedge model has head_dim 128
        assert m.source is DataSource.VENDORED
        assert m.revision is None


def test_all_models_offer_fp16_and_quantized_files():
    for model_id in EXPECTED:
        qf = load_model(model_id).quant_files
        assert Quantization.FP16 in qf
        assert Quantization.AWQ_4BIT in qf
        assert Quantization.GGUF_Q4 in qf


def test_unknown_model_returns_none():
    assert load_model("mixtral-8x7b") is None
