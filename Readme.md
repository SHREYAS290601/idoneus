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
pip install idoneus
idoneus profile
idoneus recommend --text "fast qwen coding model on my 4090, 16k context, under 10s"
```

## Example

```text
$ idoneus recommend --gpu "RTX 4090" --model-family qwen --task coding \
    --context 16000 --output-tokens 512 --latency 10s --deployment local

#1  qwen-14b · AWQ-4bit · vLLM
    VRAM   20.3 GB ± 2.0   (estimated — calibrated +12% on this machine)
    16k headroom: tight     Confidence: medium
    Verdict: run this; verify with `idoneus benchmark --config rec.yaml`

Rejected
  qwen-32b FP16 vLLM   weights exceed 24 GB VRAM
  qwen-72b GGUF-Q4     borderline memory + latency target unlikely
```

## Commands

```text
idoneus profile     detect/normalize local hardware
idoneus recommend   ranked configs with ranges, confidence, risks, verdict
idoneus doctor      what will break for a chosen config (and how to fix it)
idoneus calibrate   learn this machine's correction factor from a few benchmarks
idoneus benchmark   measure a config and store the evidence
idoneus compare     side-by-side candidate configs
idoneus report      audited Markdown report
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
GPUs       RTX 3060 12GB · RTX 3090 24GB · RTX 4090 24GB
Models     Qwen · DeepSeek-distill · Llama (coding-capable)
Runtimes   vLLM · llama.cpp · Ollama
```

Narrow scope is what makes the recommendations accurate instead of shallow. Breadth
comes later.

## Non-Goals

Idoneus is **not** a chatbot, an AI wrapper, a VRAM calculator alone, a benchmark
runner alone, an AI-report generator, a tool that guarantees latency without
measurement, or an autonomous agent that decides for you.

## Status & Roadmap

MVP in development. Later, optional: a shared community benchmark corpus (same SQLite
schema → managed libSQL), a FastAPI service wrapping the same core, and evals that
upgrade the task-aware quality heuristic from labeled estimate to measured fact.

## Documentation

```text
Architecture.md · Plan.md · Agents.md · Data_Model.md
Rule_Engine.md  · Benchmark_Schema.md · Evaluation.md · CLI_Design.md
CLAUDE.md  (repo working guide)
```