# CLAUDE.md

Project context for Claude Code working in the Idoneus repository. Read this before
making changes. The principles below are load-bearing — they are *why* the project
exists, not style preferences. Do not relax them to make a task easier.

## What Idoneus Is

A **CLI-first LLM inference advisor**. Given a user's hardware, task, context length,
latency target, quality needs, and budget, it recommends what model + quantization +
runtime to run, why, what will break, and how to verify it.

It is **not** a chatbot, an AI wrapper, a VRAM calculator, or a benchmark runner. It
is the decision layer between those things.

**MVP wedge (stay inside it):** local coding-model advice for consumer GPUs —
RTX 3060 / 3090 / 4090 / 4070 Ti SUPER / 4080 / 5070; Qwen / DeepSeek-distill /
Llama; vLLM / llama.cpp / Ollama. The canonical list lives in `idoneus/data/wedge.yaml`;
run `idoneus data validate` after any wedge change.

## Non-Negotiable Principles

1. **Deterministic core, AI at the edges.** The source of truth is model metadata +
   hardware profile + compatibility rules + the feasibility engine + benchmark
   evidence. AI is allowed only to: parse natural language into structured
   constraints, explain rule outputs, generate reports, and audit reports. AI must
   **never** invent benchmark numbers, invent compatibility rules, override a
   deterministic fit decision, or state latency without measured evidence.

2. **Hedge the estimate, commit to the verdict.** Uncertainty qualifies numbers; it
   never dilutes the recommendation. Every `recommend`/`doctor` result must leave the
   user knowing what to do. Ranges + confidence are required; mush is not. Never
   write "this will definitely run under Xs" — write "estimated to meet Xs; run
   `idoneus benchmark` to verify."

3. **Labels are the product.** Every claim resolves to one of:
   `measured · estimated · derived_from_similar_benchmark ·
   derived_from_general_observation · unknown`. The auditor pass enforces this. A
   claim with no label is a bug.

4. **The provenance wall.** Three data tiers never mix (see `Data_Model.md`):
   - *authored* → vendored YAML in `idoneus/data/` (source of truth)
   - *fetched* → JSON cache in the OS cache dir (disposable, keyed by `model_id@revision`)
   - *measured* → SQLite in the OS data dir (precious, append-only)
   Only rows in the benchmark table are `measured`. Fetched metadata is never `measured`.

## Tech Stack

```text
Language     Python 3.11+
CLI          Typer
Validation   Pydantic (every external input → a validated model)
DB           SQLite (MVP) · libSQL/Turso (shared corpus, later) — same schema
Cache        filesystem JSON via platformdirs; HF downloads via huggingface_hub
Config       YAML / JSON
Reports      Markdown
Tests        pytest
```

No web UI in MVP. No FastAPI in MVP (it wraps the same core later; never duplicate logic).

## Commands

```text
idoneus profile     detect/normalize local hardware
idoneus recommend   ranked configs: ranges, confidence, calibration status, risks, verdict
idoneus doctor      operational risk diagnosis for a chosen config (OOM-at-context, offload, slow-runtime)
idoneus calibrate   benchmark a few configs → learn this machine's coarse correction factor
idoneus benchmark   measure a config → append to SQLite
idoneus compare     side-by-side candidate configs
idoneus report      Markdown report of a recommendation
```

`doctor` and `calibrate` are the differentiators — no competitor has them. Treat their
correctness as higher-priority than cosmetic polish elsewhere.

## Repository Layout

```text
idoneus/
  cli/            Typer commands (thin — parse args, call core, format output)
  core/
    constraints/  NL + flag parsing → validated constraint object
    hardware/     local probe + normalization
    metadata/     model-metadata loader (vendored → cache → fetch)
    compat/       compatibility filter over authored rules
    feasibility/  deterministic memory + KV-cache math, calibration application
    recommend/    candidate generation, scoring, ranking, rejection reasons
    doctor/       operational risk checks
    benchmark/    runner/wrapper + SQLite store
    report/       structured result → Markdown (AI explanation layer)
    audit/        unsupported-claim checker (runs over every report)
  data/           vendored YAML: models/ hardware/ compat/
  tests/
```

Keep `cli/` thin and `core/` pure. Core functions take structured inputs and return
structured outputs; they do not print, and they do not call AI for decisions.

## Conventions for Common Tasks

- **Add a model to the wedge:** add the id to `idoneus/data/wedge.yaml`, create
  `idoneus/data/models/<id>.yaml` with the full metadata schema (`Data_Model.md` §6.1),
  set `source: vendored`. Add a feasibility test. Run `idoneus data validate`.
- **Add a compatibility rule:** edit `idoneus/data/compat/runtime_quant.yaml`. Rules
  are authored facts — cite the runtime doc in `notes`. Never let AI generate these.
- **Add a hardware profile:** add the id to `wedge.yaml`, create
  `idoneus/data/hardware/<id>.yaml`, add an NVIDIA probe `name_rules` entry if
  auto-probe should map to it. Run `idoneus data validate`.
- **Touch the feasibility math:** it is deterministic and tested. Changing a constant
  (bytes/param, overhead, safety buffer) requires updating the corresponding test and
  noting the basis. No "AI says so" constants.
- **Touch reporting:** the report layer may use AI, but its output must pass the
  auditor. If you add a claim type, add the label it must carry.

## Guardrails / Anti-Patterns (do not do these)

- Do not write latency or memory as a single confident number — always a range with a
  confidence level and the dominant uncertainty named.
- Do not store fetched metadata in the SQLite DB, or measured results in the cache.
- Do not add a TTL to the metadata cache — entries are immutable per revision.
- Do not introduce Redis/Memcached/an in-memory cache server — this is a local CLI.
- Do not let `calibrate` apply its scalar silently to long-context configs without
  flagging that the correction is coarsest there.
- Do not emit a task-aware quality claim ("Q4 hurts coding") without the
  `derived_from_general_observation` label until real evals exist.
- Do not expand past the consumer-GPU coding wedge without an explicit request.
- Do not make the AI a decision-maker. It parses, explains, reports, and audits.

## Testing Expectations

Every change to `core/` ships with a pytest test. Required behavioral tests:
impossible FP16 config is rejected with a reason; GGUF routes to llama.cpp/Ollama;
AWQ/GPTQ routes to supported GPU runtimes; longer context raises the KV-cache
estimate; a config with a measured benchmark gets higher confidence than one without;
no report claims exact latency without a measured row; every rejected config carries a
reason string.

## When Unsure

Prefer returning `unknown` with a reason over guessing. An honest "I don't have
metadata for this model" is correct behavior, not a failure. The auditor should catch
anything that slips through, but the engine should not rely on it to stay honest.