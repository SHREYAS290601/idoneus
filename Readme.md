# Idoneus

**A CLI-first LLM inference advisor.** It tells you what model + quantization + runtime
to run on your hardware, *why*, what will break, and how to verify it — using
deterministic rules and calibrated uncertainty, not guesswork.

> *idoneus* (Latin): suitable, fit, appropriate.

---

## The Problem

Model hubs, VRAM calculators, runtime docs, and benchmark tools each answer a fragment:
*can it fit?*, *how fast is this setup I already chose?*, *what format is supported?*
None answers the question you actually have:

> Given my hardware, task, context length, latency target, quality needs, and budget —
> what should I run, why, what should I avoid, and how do I confirm it on my machine?

Idoneus is that missing decision layer.

## What It Does

- **Recommends** ranked configurations with memory as a *range + confidence*, not a
  single number that's quietly wrong.
- **Diagnoses** the failures a calculator misses — OOM at long context under
  concurrency, silent RAM offload, a runtime that "supports" your format but is slow.
- **Calibrates** to your specific machine by benchmarking a few configs and learning a
  correction factor.
- **Stays honest** — every claim is labeled `measured · estimated ·
  derived_from_similar_benchmark · derived_from_general_observation · unknown`, and an
  auditor rewrites any overconfident phrasing before you see it.

## Quickstart

```bash
pip install -e ".[dev]"
export IDONEUS_DATA_DIR="${IDONEUS_DATA_DIR:-$PWD/.idoneus-data}"

idoneus profile --gpu rtx_4090
idoneus recommend --gpu rtx_4090 --task coding --context 16384 --model-family qwen
```

## Live testing (GPU + Ollama)

For real integration testing on a machine with an NVIDIA GPU (3060/3090/4090) and
[Ollama](https://ollama.com) running:

```bash
export IDONEUS_MEASURER=ollama          # or pass --measurer ollama per command
ollama pull qwen2.5-coder:7b            # see idoneus/cli/runtime/ollama_models.yaml

idoneus test env                        # preflight: data dir, GPU probe, Ollama
idoneus test probe                      # nvidia-smi → normalized profile
idoneus test benchmark --config examples/calibrate/qwen7b-ollama-4k.yaml
idoneus test calibrate                  # benchmark 2 wedge configs + learn factor
idoneus test suite --offline            # run pytest (unit tests)
idoneus test suite --live               # preflight env, then pytest
```

The same measurer is available on the production commands:

```bash
idoneus profile                         # auto-probes via nvidia-smi when no flags
idoneus benchmark --config examples/calibrate/qwen7b-ollama-4k.yaml --measurer ollama
idoneus calibrate --gpu rtx_4090 --run --measurer ollama
```

`--measurer null` (default) keeps the honest offline stub for CI and machines without
Ollama.

See [`DEMO.md`](DEMO.md) for the full walkthrough (doctor, calibrate, report). Natural
language (`--text …`) needs a configured LLM; flags work offline.

## Example

```text
$ idoneus recommend --gpu rtx_4090 --task coding --context 16384 --model-family qwen

# Idoneus recommendation — rtx_4090

#1  qwen2.5-coder-7b · GGUF-Q5 · llama.cpp
    VRAM   5.5–6.8 GiB  (estimated)   fit: fits
    confidence: estimated
    Verdict: run this; verify with `idoneus benchmark`

#2  qwen2.5-coder-7b · GGUF-Q5 · Ollama
    VRAM   5.6–6.9 GiB  (estimated)   fit: fits
    confidence: estimated

Rejected
  qwen2.5-coder-14b · FP16 · vLLM  — model_weights_exceed_vram

Assumptions
  - memory is an uncalibrated estimate (+/-10%); run `idoneus calibrate` to tighten it
  - no measured benchmarks available yet; confidence is 'estimated' (rules only)
```

## Commands

```text
idoneus profile     detect/normalize local hardware
idoneus recommend   ranked configs with ranges, confidence, risks, verdict
idoneus doctor      what will break for a chosen config (and how to fix it)
idoneus calibrate   learn this machine's correction factor from stored benchmarks
idoneus benchmark   measure a config and store the evidence
idoneus compare     side-by-side candidate configs
idoneus report      audited Markdown report
idoneus test        live integration checks (probe, Ollama benchmark, pytest suite)
idoneus data        validate vendored wedge YAML (`data validate`)
```

## How It Stays Honest

The deterministic engine — model metadata, hardware profile, compatibility rules,
feasibility math, benchmark evidence — is the source of truth. AI is confined to
parsing your request, explaining results, writing the report, and *auditing* it. AI
never invents a number, overrides a fit decision, or claims latency without a measured
benchmark. The rule is simple: **hedge the estimate, commit to the verdict.**

## Scope (MVP)

Focused, on purpose: local coding-model advice for **consumer GPUs**.

```text
GPUs       NVIDIA RTX 30/40/50 consumer cards · selected AMD/Intel discrete cards
           Apple M2/M3 Pro/Max unified-memory profiles
Models     Qwen · DeepSeek-distill · Llama · Code Llama · Mistral · GLM
           — see `data/wedge.yaml`
Runtimes   vLLM · llama.cpp · Ollama
```

Narrow scope is what makes the recommendations accurate instead of shallow. Breadth
is still controlled by authored YAML plus `idoneus data validate`.

## Non-Goals

Idoneus is **not** a chatbot, an AI wrapper, a VRAM calculator alone, a benchmark
runner alone, an AI-report generator, a tool that guarantees latency without
measurement, or an autonomous agent that decides for you.

## Status & Roadmap

**MVP + Phase 10 hooks ready** — CLI wired end-to-end with deterministic core,
benchmark store, calibration, audited reports, Apple Silicon unified-memory support,
`recommend --config`, Ollama live measurement, an env-configured vLLM measurement
adapter, and optional Ollama-backed NL parsing. Missing runtime hooks still fail
honestly instead of fabricating measurements.

Later: shared community benchmark corpus, FastAPI service wrapping the same core, and
evals that upgrade the task-aware quality heuristic from labeled estimate to measured
fact.

## Resume bullets

- Built Idoneus, a CLI-first LLM inference decision engine that recommends model +
  quantization + runtime + hardware configurations under VRAM, context, latency,
  quality, and cost constraints — with deterministic feasibility rules, benchmark
  evidence storage, confidence-aware ranking, and AI reports audited for unsupported claims.

- Implemented a recommend-before-benchmark workflow: profile hardware, rank feasible
  configs with calibrated uncertainty ranges, diagnose operational risks (context-OOM,
  RAM offload, runtime mismatch), benchmark locally, and reuse measured TTFT, tokens/sec,
  and peak-memory data to tighten future recommendations.

## Documentation

```text
Architecture.md · Plan.md · Agents.md · Data_Model.md · DEMO.md
Rule_Engine.md  · Benchmark_Schema.md · Evaluation.md · CLI_Design.md
CLAUDE.md  (repo working guide)
```
