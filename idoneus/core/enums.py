"""Controlled vocabularies for Idoneus.

Two label families are kept strictly separate (Data_Model.md §7): ``DataSource``
records *where a fact came from*; ``ConfidenceLabel`` records *how much a claim is
trusted*. They are never mixed — fetched metadata is ``DataSource.FETCHED`` and is
**not** ``ConfidenceLabel.MEASURED``. Only a benchmark row earns ``MEASURED``.
"""

from __future__ import annotations

from enum import StrEnum


class Quantization(StrEnum):
    """Weight formats the wedge reasons about. Values match ``quant_files`` labels."""

    FP16 = "FP16"
    INT8 = "INT8"
    AWQ_4BIT = "AWQ-4bit"
    GPTQ_4BIT = "GPTQ-4bit"
    GGUF_Q4 = "GGUF-Q4"
    GGUF_Q5 = "GGUF-Q5"


class Runtime(StrEnum):
    """MVP runtimes — the consumer-GPU coding wedge (no SGLang in MVP)."""

    VLLM = "vLLM"
    LLAMA_CPP = "llama.cpp"
    OLLAMA = "Ollama"


class Task(StrEnum):
    CODING = "coding"
    REASONING = "reasoning"
    CHAT = "chat"
    SUMMARIZING = "summarizing"


class Deployment(StrEnum):
    """Where inference runs. MVP wedge is local-only (Architecture.md §2)."""

    LOCAL = "local"


class QualityTier(StrEnum):
    STRONG_CODING = "strong-coding"
    GOOD_CODING = "good-coding"
    GENERAL = "general"


class DataSource(StrEnum):
    """Where a fact came from (provenance wall, Data_Model.md §7)."""

    VENDORED = "vendored"
    FETCHED = "fetched"
    PROBED = "probed"
    LOCAL_BENCHMARK = "local_benchmark"


class ConfidenceLabel(StrEnum):
    """How much a recommendation claim is trusted. Never inferred from DataSource."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    DERIVED_FROM_SIMILAR_BENCHMARK = "derived_from_similar_benchmark"
    DERIVED_FROM_GENERAL_OBSERVATION = "derived_from_general_observation"
    UNKNOWN = "unknown"


class FitStatus(StrEnum):
    """Output of the deterministic feasibility classifier (Rule_Engine.md §5)."""

    FITS = "fits"
    BORDERLINE = "borderline"
    DOES_NOT_FIT = "does_not_fit"
    UNKNOWN = "unknown"


class ReasonCode(StrEnum):
    """Machine-readable reasons attached to every non-``fits`` result.

    Reason strings exist so explanation/audit layers never invent justifications.
    """

    # compatibility filter (Rule_Engine.md §2)
    RUNTIME_NOT_COMPATIBLE = "runtime_not_compatible"
    QUANTIZATION_UNAVAILABLE = "quantization_unavailable"
    GPU_REQUIRED_ABSENT = "gpu_required_absent"
    # feasibility (Rule_Engine.md §5)
    MODEL_WEIGHTS_EXCEED_VRAM = "model_weights_exceed_vram"
    KV_CACHE_EXCEEDS_REMAINING_MEMORY = "kv_cache_exceeds_remaining_memory"
    MODEL_FOOTPRINT_EXCEEDS_UNIFIED_MEMORY = "model_footprint_exceeds_unified_memory"
    KV_CACHE_EXCEEDS_UNIFIED_MEMORY = "kv_cache_exceeds_unified_memory"
    CONTEXT_EXCEEDS_MODEL_MAX = "context_exceeds_model_max"
    UNKNOWN_MODEL_METADATA = "unknown_model_metadata"
    # later phases (defined now, not yet emitted)
    LATENCY_TARGET_UNVERIFIED = "latency_target_unverified"
    INSUFFICIENT_BENCHMARK_EVIDENCE = "insufficient_benchmark_evidence"
