# Idoneus — Architecture

> **Idoneus is a CLI-first inference advisor.** It recommends LLM deployment
> configurations using calibrated uncertainty, operational risk diagnosis, and
> local benchmark feedback — not just static memory math.

---

## 1. Project Goal

Tell a user what model + quantization + runtime to actually run on their hardware,
*why*, what will break, and how to verify it.

Idoneus answers the question that sits between every existing tool:

> Given my hardware, task, context length, latency target, quality needs, and
> budget — what should I run, why, what should I avoid, and how do I confirm it?

It does this **deterministically first** (rules + metadata), uses **AI only at the
edges** (parsing, explanation, auditing), and is **honest about uncertainty by
construction** rather than as a disclaimer.

## 2. Target Users

- Developers running open-source LLMs locally.
- ML engineers comparing quantized models and runtimes.
- Researchers/students on limited GPUs.
- Startups choosing cost-efficient inference.

**MVP wedge (deliberately narrow):** *the local coding-model advisor for consumer
GPUs.* Everything below is built to be accurate within this slice first, then
expanded. Narrow scope is what makes the rules correct instead of shallow.

```text
GPUs:      RTX 3060 12GB · RTX 3090 24GB · RTX 4090 24GB
Models:    Qwen · DeepSeek-distill · Llama  (coding-capable)
Runtimes:  vLLM · llama.cpp · Ollama
```

## 3. Competitive Positioning

| Tool category   | Answers                          | Idoneus adds                                              |
|-----------------|----------------------------------|----------------------------------------------------------|
| VRAM calculator | "Can it fit?"                    | Ranges + confidence, ranking, rejection reasons, risk     |
| Benchmark CLI   | "How fast is *this* setup?"      | Recommendation *before* benchmark; feeds results back     |
| Runtime docs    | "What format is supported?"      | Support facts → machine-readable compatibility rules      |
| AI assistant    | "Explain my options" (may guess) | AI confined to explanation + auditing over rule outputs   |

Honest positioning, no overclaim: *few CLI-first tools combine feasibility
estimation, local calibration, operational risk diagnosis, and benchmark-backed
recommendation in one workflow.*

## 4. Why Idoneus Is Not Just a Calculator or Benchmark Tool

A bytes-per-parameter estimator is **plumbing, not the product** — everyone has it,
and everyone's is quietly wrong. Idoneus's edge lives in three layers a calculator
lacks:

1. **Calibrated wrongness.** Every estimate is a *range* with a confidence level and
   a named dominant uncertainty. The tool that knows how wrong it usually is — and
   corrects for it — beats the tool that prints one confident number.
2. **Operational risk (`doctor`).** "Fits" fails loudly and is rarely what burns
   people. Idoneus predicts the quiet failures: OOM at long context under
   concurrency, silent RAM offload, technically-supported-but-slow runtime paths.
3. **Local feedback (`calibrate`/`benchmark`).** Measured results on *your* box
   produce a correction applied to future estimates.

**Governing principle — hedge the estimate, commit to the verdict.** Uncertainty
qualifies numbers; it never dilutes the recommendation. Every `recommend` and
`doctor` call must leave the user knowing what to do next.

## 5. High-Level System Diagram

```text
            CLI input (flags or natural language)
                          │
              ┌───────────▼───────────┐
              │   Constraint parser    │  (AI: NL → structured constraints)
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Hardware profiler    │  (local probe or normalized input)
              └───────────┬───────────┘
                          │
        ┌─────────────────▼─────────────────┐
        │   Knowledge base (source of truth) │
        │   model metadata · compat rules ·  │
        │   hardware profiles · benchmarks   │
        └─────────────────┬─────────────────┘
                          │
              ┌───────────▼───────────┐
              │  Compatibility filter  │  (drop impossible combos early)
              └───────────┬───────────┘
                          │
       ┌──────────────────▼──────────────────┐
       │     Deterministic feasibility +      │
       │     calibration  → ranges + labels   │
       └──────────────────┬──────────────────┘
                          │
              ┌───────────▼───────────┐
              │  Benchmark retriever   │  (measured evidence, if any)
              └───────────┬───────────┘
                ┌─────────┴─────────┐
                ▼                   ▼
        ┌───────────────┐   ┌───────────────┐
        │ Recommendation│   │ Risk diagnosis│
        │   ranking     │   │   (doctor)    │
        └───────┬───────┘   └───────┬───────┘
                └─────────┬─────────┘
                          │
              ┌───────────▼───────────┐
              │  AI report generator   │  (structured results → prose)
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │       Auditor          │  (strip unsupported claims)
              └───────────┬───────────┘
                          │
            CLI / JSON / YAML / Markdown output
                          │
              optional benchmark run → store → improve
```

## 6. CLI-First Architecture

The CLI *is* the product; web UI is out of scope. Every capability maps to a command,
and commands share one engine — output format differs, logic does not.

```text
idoneus profile     detect/normalize local hardware
idoneus recommend   ranked configs with ranges, confidence, verdict
idoneus doctor      operational risk diagnosis for a chosen config
idoneus calibrate   benchmark a few configs → learn this machine's correction
idoneus benchmark   measure a config → store evidence
idoneus compare     side-by-side of candidate configs
idoneus report      Markdown report of a recommendation
```

`doctor` and `calibrate` are the two commands no competitor has; they are where the
differentiation becomes tangible. `recommend` always emits: estimated range,
confidence, calibration status, operational risks, and a verify command.

## 7. Data Sources

Idoneus relies on no single perfect dataset. Evidence is layered, strongest last:

```text
1. Model metadata         (params, layers, KV heads, max context, quant files)
2. Compatibility rules    (runtime × quantization × GPU/CPU support)
3. Hardware profiles      (curated + local probe)
4. Benchmark evidence     (Idoneus's own measurements — the strongest layer)
```

## 8. Model Metadata Layer

Per-model facts, curated as YAML/JSON, optionally seeded from Hugging Face config
files and model cards. Used by the feasibility engine for weight and KV-cache math.

```json
{
  "model_id": "qwen-14b",
  "family": "qwen",
  "params_billion": 14,
  "layers": 40,
  "hidden_size": 5120,
  "num_attention_heads": 40,
  "num_key_value_heads": 8,
  "max_context_tokens": 32768,
  "quality_tier": "strong-coding"
}
```

## 9. Quantization / Runtime Compatibility Layer

Runtime documentation, converted into machine-readable rules. The compatibility
filter consumes these to reject impossible combinations before any math runs.

```json
{ "runtime": "vLLM",      "quantization": "AWQ-4bit", "gpu_required": true,  "cpu_supported": false }
{ "runtime": "llama.cpp", "quantization": "GGUF-Q4",  "gpu_required": false, "cpu_supported": true  }
```

## 10. Hardware Profiler

Two paths into one normalized profile:

- **Local probe** (`profile`): GPU, VRAM, RAM, CPU, CUDA availability, OS, Apple
  Silicon / unified memory, Python env, installed runtimes.
- **Declared** (flags): user supplies GPU/VRAM/RAM directly.

```json
{ "hardware_id": "rtx_4090", "name": "RTX 4090", "vram_gb": 24, "cuda": true, "hardware_class": "consumer_gpu" }
```

The profiler reports facts only; it never estimates performance on its own.

## 11. Feasibility Engine (Deterministic Core)

Pure, rule-based, no AI. Estimates total memory and classifies fit.

```text
total memory = weight memory + KV-cache + runtime overhead
             + activation overhead + safety buffer
```

```text
weights:   FP16/BF16 ≈ 2.0 B/param · INT8 ≈ 1.0 · 4-bit ≈ 0.5 + overhead
KV-cache:  f(layers, KV heads, head dim, context, batch, precision)
```

KV-cache scaling is why a config can fit at 4k and fail at 32k — context length is a
first-class input, not an afterthought.

**Output:** `fits | borderline | does_not_fit | unknown`, each with explicit reasons
(`model_weights_exceed_vram`, `kv_cache_exceeds_remaining_memory`,
`runtime_not_compatible`, `unknown_model_metadata`, …).

### Calibration

Raw estimates are theory and run systematically off. `calibrate` benchmarks 2–3
configs on the user's machine and derives a correction applied to future estimates.

```text
Learned: this machine runs ~12% over theoretical VRAM. Applied as a buffer.
```

> **Coarse-correction caveat (architectural, not a footnote):** the MVP correction
> is a single scalar. Real deviation is *not* uniform — AWQ overhead, GGUF offload,
> and long-context KV growth each diverge differently. A scalar learned from
> chat-sized benchmarks is least trustworthy when applied to a long-context coding
> config. The engine therefore labels calibration as coarse and flags where it is
> weakest. Per-class correction is future work.

## 12. Recommendation Engine

Generates candidates, filters by compatibility, scores, and returns the top 3 plus
rejected configs with reasons. Scoring is **configurable**, not mathematical truth:

```text
score = memory_fit + latency + quality + cost + runtime_compat
      + benchmark_confidence − complexity_penalty − uncertainty_penalty
```

**Task-aware quality** is a heuristic, and is labeled as one — it carries the same
evidence label as everything else (see §15). The MVP rule:

```text
coding / reasoning  → prefer Q5 / AWQ over aggressive Q4 when memory allows
chat / summarizing  → Q4 acceptable when memory or latency is tight
```

This is a recommendation heuristic, **not** a proven task-specific quality predictor.
Real coding/reasoning evals are future work; until then the claim is labeled
`derived_from_general_observation`.

## 13. Benchmark Evidence Database

Local SQLite (PostgreSQL later). The feedback loop that turns estimates into
measurements and upgrades confidence over time.

```json
{
  "model_id": "qwen-14b", "quantization": "AWQ-4bit", "runtime": "vLLM",
  "hardware": "RTX 4090", "context_tokens": 4096, "output_tokens": 256,
  "ttft_ms": 820, "tokens_per_second": 41.5,
  "peak_vram_gb": 17.6, "peak_ram_gb": 12.4,
  "source": "local_benchmark", "measured_at": "<ts>", "confidence": "measured"
}
```

Loop: **recommend → benchmark → store → calibrate → better future recommendations.**

## 14. AI Explanation Layer

AI is the *interface*, never the source of truth. It is allowed to:

- parse natural-language constraints into validated objects;
- explain deterministic results in plain language;
- generate Markdown reports from structured outputs.

It must never invent benchmark numbers, compatibility rules, or latency claims, and
never override a deterministic fit decision.

## 15. Auditor

A required pass over every generated report. It checks each claim against the rules
and evidence object, and rewrites or removes anything unsupported.

```text
Draft:   "This will run under 10 seconds."
Audited: "Estimated to meet the 10s target based on memory estimates and similar
          benchmarks. Run `idoneus benchmark` to verify locally."
```

Every claim resolves to one label: `measured · estimated ·
derived_from_similar_benchmark · derived_from_general_observation · unknown`.
**Internal-consistency rule:** the task-aware quality heuristic (§12) is held to the
same standard — an unlabeled "Q4 hurts coding" assertion is exactly what the auditor
exists to catch.

## 16. API (Optional, Future)

A FastAPI layer can later expose the same engine over HTTP for editor plugins or
hosted use. It wraps the existing core; it does not duplicate logic. Not in MVP.

## 17. Deployment Model

- **MVP:** single Python package, local execution, SQLite alongside the user.
- **Distribution:** pip-installable CLI (Typer/Click), Pydantic-validated configs,
  YAML/JSON config files, Markdown reports.
- **Later:** optional FastAPI service; optional Next.js UI. Neither blocks MVP.

## 18. Limitations and Non-Goals

**Limitations (stated honestly, by design):**

- Estimates are ranges, not guarantees; only `measured` results are certain.
- Calibration is a coarse scalar in MVP and least reliable across quant/runtime/context classes.
- Task-aware quality is heuristic until backed by evals.

**Non-goals — Idoneus is *not*:**

- a VRAM calculator, a benchmark runner, or an AI report generator *alone*;
- a tool that guarantees exact latency without measurement;
- an autonomous agent that makes decisions for the user;
- a universal catalog — scope is the consumer-GPU coding wedge first.