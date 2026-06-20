# Idoneus — Plan

---

## 1. MVP Definition

A working CLI that, for the **consumer-GPU coding wedge** (RTX 3060/3090/4090; Qwen /
DeepSeek-distill / Llama; vLLM / llama.cpp / Ollama), can: profile hardware, recommend
ranked configs with calibrated ranges and confidence, diagnose operational risk
(`doctor`), benchmark a config, learn a per-machine correction (`calibrate`), and emit
an audited report — all offline for curated models, with honesty enforced by labels.

## 2. Phase Plan

Each phase lists deliverables and the acceptance criteria that close it.

### Phase 0 — Product Definition
- Deliverables: README, problem statement, target users, MVP scope, non-goals, CLI-first direction.
- Accept: a reader understands what Idoneus is and is not in one pass; wedge is explicit.

### Phase 1 — Knowledge Base
- Deliverables: curated model metadata YAML, hardware profiles, quantization profiles, runtime compatibility table.
- Accept: the wedge resolves entirely from vendored data with no network call.

### Phase 2 — Deterministic Feasibility Engine
- Deliverables: weight + KV-cache + overhead + safety-buffer estimators; fit/borderline/fail classifier; reason codes.
- Accept: every required deterministic test case in `Evaluation.md` §3 passes; constants are test-pinned.

### Phase 3 — Recommendation Engine
- Deliverables: candidate generator, compatibility filter, scoring/ranking, rejected-config tracker, top-3 output.
- Accept: ranking produces top-3 + reasoned rejections; weights are configurable.

### Phase 4 — Benchmark Ingestion
- Deliverables: benchmark schema, local SQLite store, `idoneus benchmark`, result parser, confidence-upgrade logic, `calibrate`.
- Accept: a measured row upgrades a config's label on the next `recommend`; calibration tightens estimates.

### Phase 5 — AI Explanation Layer
- Deliverables: NL constraint parser, explainer, report generator, auditor, Markdown output.
- Accept: `unsupported_claim_rate = 0` and `report_factuality = 0` across demo scenarios.

### Phase 6 — CLI MVP
- Deliverables: `profile`, `recommend`, `doctor`, `calibrate`, `benchmark`, `compare`, `report`; JSON/YAML/Markdown export.
- Accept: every command honors the contracts and exit codes in `CLI_Design.md`.

### Phase 7 — Evaluation & Demo
- Deliverables: test suite, sample configs, demo scenarios, known-hardware examples, README demo, resume bullets.
- Accept: demo runs end-to-end on a real machine; eval gates are green.

### Phase 8 — Wedge expansion (NVIDIA)
- Deliverables: `wedge.yaml` registry, probe rules, 3 new GPUs (4070 Ti Super, 4080, 5070), 2 new models, `idoneus data validate`, wedge-gated candidates.
- Accept: `data validate` passes; new entries are YAML + test only; ambiguous VRAM never guessed.

### Phase 9 — Apple Silicon
- Deliverables: M-series profiles, unified-memory feasibility, Apple probe, Ollama/llama.cpp wedge.
- Accept: `profile` on Mac without `--gpu`; honest unified-memory labels.

### Phase 10 — Runtimes & CLI gaps
- Deliverables: vLLM measurer adapter, `recommend --config`, calibrate from stored
  rows or `--run`, NL `--text` with configured Ollama LLM.
- Accept: Plan §8 demo on NVIDIA with vLLM or Ollama; auditor gates unchanged.

## 3. Indicative Week-by-Week

```text
W1   Phase 0 + Phase 1 (definition + knowledge base)
W2   Phase 2 (feasibility engine + tests)
W3   Phase 3 (recommendation + ranking)
W4   Phase 4 (benchmark store + calibrate)
W5   Phase 5 (explanation + auditor)
W6   Phase 6 (CLI surface) + Phase 7 (eval, demo, polish)
```

Timeline is indicative; the dependency order (1→2→3→4→5→6) is firm. `doctor` lands
with the engine (P2–P3); `calibrate` with benchmarks (P4).

## 4. Risks

```text
metadata gaps             → return unknown, never guess; expand curated set over time
estimate error            → ship ranges + calibration; never single confident numbers
calibration over-reach    → label coarse scalar; flag long-context weakness; per-class later
hallucinated claims       → auditor gate before any user-facing text; zero-tolerance metric
scope creep               → wedge is enforced in CLAUDE.md; expansion needs an explicit decision
runtime/version drift      → record runtime/driver versions as part of benchmark identity
```

## 5. What Not to Build Yet

Web UI; FastAPI service; shared/managed corpus; every model family and GPU; an
autonomous agent; a proven task-specific quality predictor (heuristic only until evals).

## 6. Testing Plan

Unit tests for all deterministic logic (fit, KV-cache scaling, routing, reason codes);
behavioral tests for the `Evaluation.md` §3 list; an auditor pass over every generated
report in CI with the two hard gates. Every `core/` change ships with a test.

## 7. Evaluation Metrics

Per `Evaluation.md` §1. Hard gates: `unsupported_claim_rate = 0`,
`report_factuality = 0`.

## 8. Demo Script

```text
1. idoneus profile                          → show detected 4090
2. idoneus recommend --text "fast qwen coding model on my 4090, 16k context, under 10s"
                                             → top-3 with ranges, confidence, verdict, rejections
3. idoneus doctor --config rec.yaml          → surface the 16k context-OOM risk + fix
4. idoneus calibrate                         → learn this machine's correction
5. idoneus recommend (again)                 → tighter ranges, calibration noted
6. idoneus benchmark --config rec.yaml       → measure; label upgrades to measured
7. idoneus report --format md                → audited report, every claim labeled
```

## 9. README Checklist

```text
□ one-line thesis  □ problem  □ quickstart  □ example recommend output
□ command table    □ honesty/labels section  □ non-goals  □ status + roadmap
```

## 10. Resume Bullets

```text
- Built Idoneus, a CLI-first LLM inference decision engine that recommends model +
  quantization + runtime + hardware configurations under VRAM, context, latency,
  quality, and cost constraints — with deterministic feasibility rules, benchmark
  evidence storage, confidence-aware ranking, and AI reports audited for unsupported claims.

- Implemented a recommend-before-benchmark workflow: profile hardware, rank feasible
  configs with calibrated uncertainty ranges, diagnose operational risks (context-OOM,
  RAM offload, runtime mismatch), benchmark locally, and reuse measured TTFT, tokens/sec,
  and peak-memory data to tighten future recommendations.
```
