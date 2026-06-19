# Idoneus — CLI Design

The CLI *is* the product. It should feel like a real developer tool: predictable
flags, machine-readable output on demand, honest verdicts, and stable exit codes.

---

## 1. Principles

- **Every capability is a command; one engine underneath.** Output format differs by
  flag, logic does not (see `Architecture.md` §6).
- **Human output by default, `--json` for machines.** Same data, two renderings.
- **Hedge the estimate, commit to the verdict.** Every result ends with a concrete
  next action. Numbers are ranges with confidence; the recommendation is decisive.
- **Labels are visible.** Each claim shows its confidence label inline.

## 2. Global Conventions

```text
--json                 emit structured JSON instead of formatted text
--format md|json|yaml|csv   (report/export contexts)
--neutral              suppress the opinionated verdict; list ranked options only
--explain              include the plain-language "why" for each result
--quiet                errors only
--config <file>        load a saved config (YAML/JSON)
-h / --help            per-command help
```

### Exit Codes

```text
0  success — a usable recommendation/result was produced
1  usage error — bad flags or arguments
2  no feasible configuration found under the constraints
3  unknown — insufficient metadata/evidence to decide (not a crash)
4  environment error — profiling or benchmark execution failed
```

Exit `3` is a first-class honest outcome, distinct from a crash (`4`). Scripts can
branch on it.

## 3. Commands

### `idoneus profile`

Detect and normalize local hardware.

```text
In:   (none) | --gpu --vram --ram (override/declare)
Out:  hardware profile (Data_Model §6.2). source = probed | vendored
Exit: 0 on success; 4 if probing fails (falls back to asking for --gpu/--vram)
```

```bash
$ idoneus profile
RTX 4090 · 24 GB VRAM · 64 GB RAM · CUDA 12.x · Linux · vLLM detected
```

### `idoneus recommend`

Ranked configurations under the constraints.

```text
In:   --gpu --vram --ram --model-family --task --context --output-tokens
      --latency --deployment   | natural language via --text "..."
      | --config <file>
Out:  top 3 configs (range, confidence, calibration status, risks, verify cmd),
      rejected configs with reasons, fallback, assumptions
Exit: 0 found; 2 none feasible; 3 metadata unknown
```

```bash
$ idoneus recommend --gpu "RTX 4090" --model-family qwen --task coding \
    --context 16000 --output-tokens 512 --latency 10s --deployment local

#1  qwen-14b · AWQ-4bit · vLLM
    VRAM   20.3 GB ± 2.0   (estimated — calibrated +12% on this machine)
    16k headroom: tight     Confidence: medium
    Verdict: run this; verify with `idoneus benchmark --config rec.yaml`

Rejected
  qwen-32b FP16 vLLM   weights exceed 24 GB VRAM
  qwen-72b GGUF-Q4     borderline memory + latency target unlikely

Assumptions
  latency estimated (no measured benchmark for this exact pair)
```

### `idoneus doctor`

Operational risk diagnosis for a chosen config — *what will break*, separate from
*does it fit*.

```text
In:   --config <file>  (or the same constraint flags + chosen model)
Out:  per-risk findings: load, context-OOM, concurrency, RAM-offload,
      runtime-mismatch — each pass/warn/fail with a reason and a fix
Exit: 0 no blocking risks; 2 a blocking risk found; 3 unknown
```

```bash
$ idoneus doctor --config qwen14b-awq.yaml
✓ loads at batch=1
✗ OOM risk at 16k context under concurrency  → KV-cache exceeds headroom
⚠ Ollama would offload to RAM here (~4 tok/s)  → use vLLM
Fix: reduce context to 8k, or drop to a 7B/8B model
```

### `idoneus calibrate`

Benchmark a few configs on this machine and learn a correction factor applied to
future estimates.

```text
In:   (auto-selects 2-3 small configs) | --configs a.yaml b.yaml
Out:  learned correction_factor + scope + where it is least reliable
      (Data_Model §6.5). Persists to SQLite.
Exit: 0 learned; 4 benchmark execution failed
```

```bash
$ idoneus calibrate
Ran 3 configs. This machine runs ~12% over theoretical VRAM.
Applied as a coarse scalar. Least reliable for long-context configs — verify those.
```

### `idoneus benchmark`

Measure one config and append evidence.

```text
In:   --config <file>  [--context --output-tokens --batch-size]
Out:  measured TTFT, tokens/sec, peak VRAM/RAM → appended to SQLite (confidence=measured)
Exit: 0 measured; 4 execution failed
```

### `idoneus compare`

Side-by-side of candidate configs.

```text
In:   --configs a.yaml b.yaml [c.yaml ...]
Out:  aligned table: fit, est. memory (range), confidence, risks, measured?
Exit: 0
```

### `idoneus report`

Render a recommendation as a document.

```text
In:   --config <file> | a prior recommendation id   --format md|json|yaml
      --output <path>
Out:  audited report (passes the Auditor before write)
Exit: 0
```

## 4. Output Honesty Rules (enforced in formatting)

- Memory/latency always rendered as a range + confidence, never a bare number.
- Every claim shows its label: `measured | estimated | derived_* | unknown`.
- Forbidden phrasings ("this will definitely…", "this is the best model") are
  rewritten by the Auditor before any text reaches the terminal.
- `--neutral` removes the verdict line but never removes the labels or ranges.