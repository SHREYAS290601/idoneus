# Idoneus — Rule Engine

The rule engine is **deterministic and AI-free**. Given metadata, a hardware profile,
compatibility rules, and (optionally) benchmark evidence, it produces fit
classifications, risk findings, and a ranking. AI never enters this layer; it only
explains the layer's outputs downstream.

---

## 1. Pipeline

```text
candidates → compatibility filter → feasibility (memory + KV) → calibration
          → evidence lookup → risk checks (doctor) → scoring → ranking
```

Each stage can short-circuit a candidate with an explicit reason; nothing is dropped
silently.

## 2. Compatibility Filter

Drops impossible combinations before any math, using authored rules
(`Data_Model.md` §6.3).

```text
reject if  runtime requires GPU and hardware has no CUDA
reject if  runtime does not support the quantization
reject if  quantization not available for the model (quant_files)
route      GGUF → llama.cpp / Ollama ;  AWQ/GPTQ → GPU runtimes (vLLM, SGLang)
```

Reason codes: `runtime_not_compatible`, `quantization_unavailable`,
`gpu_required_absent`.

## 3. Feasibility — Memory Estimate

```text
total = weight_memory + kv_cache + runtime_overhead + activation_overhead + safety_buffer
```

### Weight memory

```text
bytes/param:  FP16/BF16 = 2.0   INT8 = 1.0   4-bit ≈ 0.5 + overhead
weight_gb = params_billion * 1e9 * bytes_per_param / 1e9 / (constant per Data_Model)
```

Worked guide: `14B FP16 ≈ 28 GB` weights; `14B 4-bit ≈ 7–9 GB` depending on quant
overhead. Constants live in one config module and are test-pinned — changing one
requires updating its test and citing the basis (see `CLAUDE.md`).

### KV-cache

```text
kv_bytes = 2 (K and V)
         * layers
         * num_key_value_heads
         * (hidden_size / num_attention_heads)   # head dim
         * context_tokens
         * batch_size
         * bytes_per_element (precision)
```

KV-cache scales with context, which is why a config can pass at 4k and fail at 32k.
Context length is a required input, not a default.

### Overheads and buffer

```text
runtime_overhead     per-runtime constant (vLLM paged-attention, llama.cpp, etc.)
activation_overhead  small fraction of weights
safety_buffer        explicit margin so "fits" is not knife-edge
```

## 4. Calibration Application

If a calibration factor exists for this hardware (`Data_Model.md` §6.5), apply it and
widen the reported band:

```text
estimate_calibrated = estimate_raw * correction_factor
report as a RANGE, not a point, with the dominant uncertainty named
```

The scalar is `coarse_scalar` in MVP. The engine flags reduced reliability for
long-context or unusual quant/runtime configs rather than applying it silently.

## 5. Fit Classification

```text
fits          calibrated estimate + buffer ≤ available memory
borderline    estimate within buffer of the limit, or band straddles the limit
does_not_fit  estimate exceeds available memory
unknown       missing metadata, no calibration, or no comparable evidence
```

Reason codes attach to every non-`fits` result:

```text
model_weights_exceed_vram      kv_cache_exceeds_remaining_memory
runtime_not_compatible         unknown_model_metadata
latency_target_unverified      insufficient_benchmark_evidence
```

## 6. Operational Risk Checks (`doctor`)

Distinct from fit. These predict the *quiet* failures a calculator misses.

```text
load_risk            weights + minimal KV fit at batch=1?
context_oom_risk     does KV at the requested context consume the headroom?
concurrency_risk     does KV at batch>1 push past the limit?
offload_risk         will this runtime silently spill to RAM (→ slow), e.g. Ollama
                     when VRAM is short?
runtime_mismatch     technically-supported but materially slower than the right path?
```

Each returns `pass | warn | fail` with a reason and a concrete fix (reduce context,
change runtime, smaller model). A `fail` is a blocking risk (CLI exit 2).

## 7. Scoring and Ranking

Configurable weighted sum; **not** mathematical truth.

```text
score = w1*memory_fit + w2*latency + w3*quality + w4*cost
      + w5*runtime_compat + w6*benchmark_confidence
      - w7*complexity_penalty - w8*uncertainty_penalty
```

```text
benchmark_confidence  measured > derived_from_similar > estimated > unknown
quality               task-aware: coding/reasoning penalize aggressive Q4
                      (labeled derived_from_general_observation until evals exist)
uncertainty_penalty   grows when the estimate band is wide or evidence is thin
```

Weights are user-overridable; defaults are tuned for the consumer-GPU coding wedge.

## 8. Task-Aware Quality Rule (MVP heuristic)

```text
coding / reasoning  → prefer Q5 / AWQ over aggressive Q4 when memory allows
chat / summarizing  → Q4 acceptable when memory or latency is tight
```

This is a heuristic and is labeled `derived_from_general_observation`. It must never
be presented as a measured quality predictor; real coding/reasoning evals upgrade the
label later (see `Evaluation.md`).

## 9. Determinism Guarantees

- Same inputs → same outputs, always (constants and rules are static data).
- No randomness, no network, no AI in this layer.
- Every rejection and every risk carries a machine-readable reason code, so the
  explanation and audit layers never have to invent justifications.