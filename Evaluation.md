# Idoneus — Evaluation

Idoneus is judged on two things above all: **are its deterministic decisions correct**,
and **does it stay honest about uncertainty**. Speed and polish are secondary.

---

## 1. Metrics

```text
memory_fit_correctness        fit/borderline/fail vs. ground truth (measured)
compatibility_correctness     routing & rejection match authored rules
ranking_quality               does the top recommendation hold up under benchmark?
latency_estimate_error        |estimate − measured| where a benchmark exists
unsupported_claim_rate        claims with no label or no backing / total claims  → target 0
report_factuality             auditor-flagged statements per report             → target 0
calibration_improvement       estimate error before vs. after `calibrate`
evidence_reuse_correctness    near matches labeled derived_*, not measured
unknown_handling              fraction of genuinely-undecidable cases returned as unknown (not guessed)
cli_usability                 task-completion + clarity (qualitative)
```

The two hard gates: `unsupported_claim_rate = 0` and `report_factuality = 0`. A build
that violates either fails regardless of other scores — they encode the thesis.

## 2. Methodology

- **Deterministic checks** (compatibility, fit, reasons) are unit-tested against
  fixtures — exact, repeatable, no AI.
- **Estimate accuracy** is measured only where a benchmark row exists; report error as
  a distribution, not a single number, and always against `measured` rows.
- **Honesty** is checked by running the Auditor over generated reports and counting
  surviving unsupported claims (should be zero) and by scanning for forbidden
  phrasings ("definitely", "best model", bare numbers without ranges).
- **Ranking** is validated by benchmarking the top-1 and a rejected alternative and
  confirming the ranking direction was right (the winner should not lose on the metric
  that drove its rank).

## 3. Required Test Cases

```text
✓ FP16 config exceeding VRAM is rejected with model_weights_exceed_vram
✓ GGUF config routes to llama.cpp / Ollama
✓ AWQ / GPTQ config routes to a supported GPU runtime (vLLM / SGLang)
✓ raising context from 4k → 32k raises the KV-cache estimate (and can flip fit)
✓ a config with a measured benchmark ranks with higher confidence than one without
✓ no report claims exact latency without a measured row
✓ every rejected config carries a reason code
✓ a near-match benchmark is labeled derived_from_similar_benchmark, never measured
✓ unknown metadata yields exit 3 + unknown_model_metadata, not a guess
✓ doctor flags context-OOM and RAM-offload risks distinctly from fit
✓ calibrate reduces estimate error on a held-out config on the same machine
✓ task=coding penalizes aggressive Q4 relative to task=chat (labeled heuristic)
```

## 4. Evidence-Backed Quality (later)

The task-aware quality heuristic stays labeled `derived_from_general_observation`
until backed by real evals: small coding (HumanEval-style) and reasoning suites run
across quantization levels, so "Q4 hurts coding" becomes a measured claim with a
magnitude. Until then it is explicitly a heuristic and evaluated only for *direction*,
not accuracy.

## 5. What Good Looks Like (MVP)

```text
- Correct fit/reject on the curated wedge with explained reasons.
- Zero unsupported claims and zero auditor escapes across the demo scenarios.
- Calibration measurably tightens estimates on the test machine.
- Every output a user sees carries a confidence label and a next action.
```