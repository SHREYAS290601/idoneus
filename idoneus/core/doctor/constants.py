"""Pinned `doctor` thresholds (Rule_Engine.md §6).

Like the feasibility constants, these are test-locked: a threshold cannot drift without
a deliberate edit and a cited basis (CLAUDE.md). They are deliberately conservative
operating points, not measured facts — `idoneus calibrate` (Phase 4) does not change
them, but real benchmarks later may justify revisiting the concurrency batch.
"""

from __future__ import annotations

from ..enums import Quantization, Runtime

#: Batch size used to probe the concurrency risk. Basis: a small concurrent-serving /
#: light multi-agent load — enough to expose KV growth past batch=1 without assuming a
#: production server. User-overridable via the diagnose() argument.
DOCTOR_CONCURRENCY_BATCH: int = 4

#: Minimal context used to probe whether the model loads at all (weights + a little KV
#: at batch=1). Basis: a token count small enough that KV is negligible, so a failure
#: here is a weight-footprint problem, not a context problem.
DOCTOR_LOAD_MIN_CONTEXT: int = 512

#: Runtimes that silently spill to system RAM when VRAM is short (rather than OOM-ing),
#: trading a crash for a large slowdown. Basis: llama.cpp/Ollama CPU-offload behavior
#: (compat table notes). vLLM instead OOMs, so it is not an offload risk.
OFFLOAD_RUNTIMES: frozenset[Runtime] = frozenset({Runtime.OLLAMA, Runtime.LLAMA_CPP})

#: The GPU-resident quant the runtime_mismatch check points toward when a GGUF/offload
#: path is chosen on a CUDA box. Structural preference, not a measured speed claim.
GPU_RESIDENT_QUANT: Quantization = Quantization.AWQ_4BIT
GPU_RESIDENT_RUNTIME: Runtime = Runtime.VLLM
