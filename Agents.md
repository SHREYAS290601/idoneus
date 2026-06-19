# Idoneus — Agents

Agents in Idoneus are **bounded assistants, not autonomous decision-makers.** Each has
one job, declared inputs and outputs, allowed tools, and explicit forbidden actions.
None of them decides what the user should run — the deterministic rule engine does
that (see `Rule_Engine.md`).

---

## 1. Philosophy

AI is the *interface and reporting layer*, never the source of truth. The source of
truth is:

```text
model metadata + hardware profile + compatibility rules
+ deterministic feasibility engine + benchmark evidence + scoring engine
```

Agents parse, normalize, explain, retrieve, report, and audit over that truth. An
agent that "decides" or invents data is a bug, not a feature.

## 2. Strict Source-of-Truth Rule

No agent may: invent benchmark numbers, invent compatibility rules, override a fit
decision, or state latency without measured evidence. Every agent output is traceable
to rule-engine outputs or stored evidence.

## 3. The Six Agents

### 3.1 Intent Parser

```text
Purpose   natural language / flags → validated constraint object (Pydantic)
In        user text or CLI args
Out       constraints: gpu, vram_gb, ram_gb, model_family, task, context_tokens,
          output_tokens, latency_target_s, deployment
Tools     none (parsing only)
Forbidden recommending configs; filling unstated constraints with guesses
Failure   ambiguous input → ask one clarifying question or mark fields unknown
Example   "fast Qwen coding model on a 4090 under 10s" →
          {gpu: RTX 4090, vram_gb: 24, model_family: qwen, task: coding,
           latency_target_s: 10, deployment: local}
```

### 3.2 Hardware Profiler

```text
Purpose   local probe or declared specs → normalized hardware profile
In        probe output, or --gpu/--vram/--ram
Out       hardware profile (Data_Model §6.2)
Tools     local system probe
Forbidden estimating performance on its own
Failure   probe fails → request --gpu/--vram explicitly (CLI exit 4)
```

### 3.3 Feasibility Explainer

```text
Purpose   turn deterministic fit/risk results into plain language
In        rule-engine output (fit status, reason codes, risk findings)
Out       human-readable explanation with labels intact
Tools     none
Forbidden changing any rule decision; introducing new numbers
Example   reason kv_cache_exceeds_remaining_memory →
          "fits at 4k but the 16k KV-cache overruns your VRAM headroom"
```

### 3.4 Benchmark Retriever

```text
Purpose   find evidence matching a candidate config + workload
In        candidate configs
Out       graded matches with confidence labels (Benchmark_Schema §3)
Tools     SQLite read
Forbidden fabricating missing benchmarks; upgrading a near match to "measured"
Failure   no match → return "none" → engine uses estimated/unknown
```

### 3.5 Recommendation Reporter

```text
Purpose   assemble the final user-facing report
In        ranked configs, rejected configs (+reasons), evidence, assumptions
Out       Markdown / terminal report
Tools     none (composition only)
Forbidden adding unsupported performance claims; dropping uncertainty
Rule      hedge the estimate, commit to the verdict
```

### 3.6 Auditor

```text
Purpose   verify every claim is supported by rules or evidence
In        draft report + evidence object
Out       clean report, or the list of unsupported claims (rewritten/removed)
Tools     none
Forbidden silently approving an unsupported claim
Example   "will run under 10s" with no measured row →
          "estimated to meet 10s; run `idoneus benchmark` to verify"
```

## 4. State Machine

```text
START
  → Intent Parser            (constraints)
  → Hardware Profiler        (profile)
  → [rule engine: candidates → compat filter → feasibility → calibration]
  → Benchmark Retriever      (evidence + labels)
  → [rule engine: risk checks → scoring → ranking]
  → Recommendation Reporter  (draft)
  → Auditor                  (clean report | unsupported claims → loop back to Reporter)
  → CLI output
  → [optional] benchmark → store → confidence upgrades next run
END
```

The Auditor is a gate: a draft with unsupported claims returns to the Reporter; it
does not pass through.

## 5. Guardrails

- Agents exchange **structured objects**, not free text, wherever possible.
- Every claim carries a label (`measured | estimated | derived_* | unknown`).
- The rule engine is upstream of all explanation agents; explanation never feeds back
  into a decision.
- `unknown` is a valid agent output and must propagate, not be smoothed over.

## 6. Anti-Patterns (do not build)

- An agent that picks the final config "because it seems best."
- An agent that fills a missing benchmark with a plausible number.
- An agent that rewrites a `does_not_fit` into a softer message.
- A "general assistant" agent with broad tools and no declared boundary.
- Chained agents with no auditor gate before user-facing output.