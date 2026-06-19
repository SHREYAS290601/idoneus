"""Pinned feasibility constants — the single source of truth for the memory math.

No other module may hardcode any of these numbers. Each value carries a cited basis
and is locked by ``tests/test_constants.py``; changing one requires updating that test
and the basis (per CLAUDE.md). There are no "looks-right" constants here.

All memory is computed in **GiB** (1 GiB = 2**30 bytes), and ``HardwareProfile.vram_gb``
is interpreted as GiB so estimates and the limit share one unit.
"""

from __future__ import annotations

from ..enums import Quantization, Runtime

#: Bytes in one GiB. We work in GiB end-to-end (matches reported GPU VRAM capacity).
BYTES_PER_GIB: int = 2**30

# --------------------------------------------------------------------------- #
# Weight memory: bytes per parameter, keyed by quantization.
#   FP16/INT8: definitional (16-bit / 8-bit weights).
#   4-bit GPU quant (AWQ/GPTQ): 4-bit weights + FP16 group scales + packed zeros at
#     group_size 128 -> ~4.4 effective bits/param -> ~0.55 B/param.
#   GGUF k-quants: llama.cpp reports Q4_K_M ~4.8 bpw and Q5_K_M ~5.5 bpw, giving
#     ~0.60 and ~0.70 B/param respectively.
# --------------------------------------------------------------------------- #
BYTES_PER_PARAM: dict[Quantization, float] = {
    Quantization.FP16: 2.0,
    Quantization.INT8: 1.0,
    Quantization.AWQ_4BIT: 0.55,
    Quantization.GPTQ_4BIT: 0.55,
    Quantization.GGUF_Q4: 0.60,
    Quantization.GGUF_Q5: 0.70,
}

#: KV-cache element size. KV cache defaults to FP16 (2 bytes) in vLLM/llama.cpp and is
#: INDEPENDENT of weight quantization — a 4-bit-weight model still keeps FP16 KV.
KV_BYTES_PER_ELEMENT: float = 2.0

# --------------------------------------------------------------------------- #
# Per-runtime fixed overhead (GiB): CUDA/framework context + working buffers held
# beyond weights+KV. These are the LEAST-certain constants — conservative engineering
# margins, not measured facts. They are exactly what `idoneus calibrate` corrects in
# Phase 4; the engine flags them as coarse rather than presenting them as precise.
#   vLLM:      CUDA context (~0.6 GiB) + CUDA-graph / paged-attention working set.
#   llama.cpp: lightweight compute buffer.
#   Ollama:    wraps llama.cpp with a slightly larger resident footprint.
# --------------------------------------------------------------------------- #
RUNTIME_OVERHEAD_GIB: dict[Runtime, float] = {
    Runtime.VLLM: 2.0,
    Runtime.LLAMA_CPP: 0.5,
    Runtime.OLLAMA: 0.6,
}

#: Activation working set as a fraction of weight memory (batch=1 inference). Coarse
#: MVP modeling choice; activations are a small fraction of weights at low batch.
ACTIVATION_FRACTION: float = 0.05

#: Keep-free margin (GiB) so a "fits" verdict is not knife-edge.
SAFETY_BUFFER_GIB: float = 1.0

#: Uncertainty of an UNCALIBRATED point estimate, as a +/- fraction. Until `calibrate`
#: learns a per-machine factor (Phase 4), every estimate is reported as a band of
#: point * (1 +/- MODELING_ERROR). This is the dominant uncertainty pre-calibration.
MODELING_ERROR: float = 0.10

#: Uncertainty of a CALIBRATED point estimate, as a +/- fraction. Once a per-machine
#: scalar removes the systematic bias, the residual band is smaller. Basis: roughly half
#: the uncalibrated MODELING_ERROR — coarse but tighter; per-class correction (which
#: would tighten further) is future work (Architecture.md §11).
CALIBRATED_MODELING_ERROR: float = 0.05

#: Context (tokens) beyond which a coarse calibration scalar is least reliable. A scalar
#: learned from chat-sized (<= this) benchmarks does not capture long-context KV growth,
#: so beyond the ceiling the engine keeps the WIDE uncalibrated band and flags it rather
#: than narrowing silently (Architecture.md §11, Data_Model.md §6.5). Aligned to a
#: CONTEXT_BANDS edge.
CALIBRATION_LONGCTX_CEILING_TOKENS: int = 8192

#: Context-length buckets (upper-inclusive, tokens) used to grade benchmark evidence
#: reuse (Benchmark_Schema.md §3). Aligned to common power-of-two context settings.
CONTEXT_BANDS: tuple[int, ...] = (4096, 8192, 16384, 32768)


def context_band(context_tokens: int) -> int:
    """Return the upper edge of the band ``context_tokens`` falls in.

    Values above the largest defined band map to that largest band's edge, so a 64k
    request still resolves to a deterministic bucket.
    """
    for edge in CONTEXT_BANDS:
        if context_tokens <= edge:
            return edge
    return CONTEXT_BANDS[-1]
