"""Evaluation.md §3 — required test-case registry.

Each gate maps a spec bullet to the test(s) that prove it. The meta-tests here verify
those proofs still exist; the assertions live in the referenced modules.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import pytest

# (description, module dotted path, test function names)
EVAL_GATES: list[tuple[str, str, Sequence[str]]] = [
    (
        "FP16 config exceeding VRAM is rejected with model_weights_exceed_vram",
        "tests.test_feasibility_classify",
        ("test_fp16_over_vram_rejected_with_weights_reason",),
    ),
    (
        "GGUF config routes to llama.cpp / Ollama",
        "tests.test_compat_filter",
        ("test_gguf_routes_to_llama_cpp_and_ollama",),
    ),
    (
        "AWQ / GPTQ config routes to a supported GPU runtime (vLLM)",
        "tests.test_compat_filter",
        ("test_awq_routes_to_vllm", "test_gptq_routes_to_vllm"),
    ),
    (
        "raising context from 4k → 32k raises the KV-cache estimate (and can flip fit)",
        "tests.test_feasibility_classify",
        ("test_context_flip_4k_fits_32k_does_not",),
    ),
    (
        "a config with a measured benchmark ranks with higher confidence than one without",
        "tests.test_benchmark_retriever",
        ("test_measured_row_upgrades_and_lifts_config_in_recommend",),
    ),
    (
        "no report claims exact latency without a measured row",
        "tests.test_recommend_engine",
        ("test_no_exact_latency_claim_without_a_measured_row",),
    ),
    (
        "every rejected config carries a reason code",
        "tests.test_recommend_engine",
        ("test_every_rejected_config_has_a_reason",),
    ),
    (
        "a near-match benchmark is labeled derived_from_similar_benchmark, never measured",
        "tests.test_benchmark_retriever",
        ("test_different_hardware_is_near_derived",),
    ),
    (
        "unknown metadata yields exit 3 + unknown_model_metadata, not a guess",
        "tests.test_feasibility_classify",
        ("test_unknown_metadata_yields_unknown_reason",),
    ),
    (
        "doctor flags context-OOM and RAM-offload risks distinctly from fit",
        "tests.test_doctor",
        ("test_context_oom_and_offload_are_flagged_distinctly",),
    ),
    (
        "calibrate reduces estimate error on a held-out config on the same machine",
        "tests.test_calibrate",
        ("test_calibrate_reduces_error_on_held_out_config",),
    ),
    (
        "task=coding penalizes aggressive Q4 relative to task=chat (labeled heuristic)",
        "tests.test_recommend_engine",
        ("test_coding_prefers_q5_over_q4_in_ranking_all_else_equal",),
    ),
]

HARD_GATES: list[tuple[str, str, Sequence[str]]] = [
    (
        "unsupported_claim_rate = 0 and report_factuality = 0 on demo scenarios",
        "tests.test_auditor",
        ("test_generated_reports_meet_both_hard_gates",),
    ),
]


@pytest.mark.parametrize(
    ("description", "module_path", "test_names"),
    EVAL_GATES + HARD_GATES,
    ids=[g[0] for g in EVAL_GATES + HARD_GATES],
)
def test_eval_gate_is_implemented(description, module_path, test_names):
    mod = importlib.import_module(module_path)
    for name in test_names:
        assert hasattr(mod, name), f"{description!r}: missing {module_path}.{name}"


def test_cli_unknown_metadata_exits_3():
    """Evaluation §3 CLI proof for doctor (unknown model in --config)."""
    mod = importlib.import_module("tests.test_cli_doctor_compare")
    assert hasattr(mod, "test_doctor_unknown_model_exits_3")


def test_cli_recommend_unknown_exits_3():
    """Evaluation §3 CLI proof for recommend (all-unknown candidate pool)."""
    mod = importlib.import_module("tests.test_cli_profile_recommend")
    assert hasattr(mod, "test_recommend_all_unknown_exits_3")


def test_example_configs_load():
    from pathlib import Path

    from idoneus.cli.config import load_run_config

    root = Path(__file__).resolve().parents[1] / "examples"
    for name in ("rtx4090-qwen14b-awq.yaml", "rtx3060-qwen14b-gguf-ollama.yaml"):
        cfg = load_run_config(root / name)
        assert cfg.resolve_model() is not None
        assert cfg.resolve_hardware() is not None


def test_wedge_validate_gate():
    from idoneus.core.wedge.loader import validate_wedge

    assert validate_wedge() == []
