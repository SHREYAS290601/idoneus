# Idoneus Demo Walkthrough

Flag-based walkthrough aligned with the current MVP. Steps that need a real GPU probe,
benchmark runner, or configured LLM are called out honestly — the CLI exits with the
correct code instead of guessing.

Prerequisites:

```bash
pip install -e ".[dev]"
export IDONEUS_DATA_DIR="${IDONEUS_DATA_DIR:-$PWD/.idoneus-data}"
export IDONEUS_CACHE_DIR="${IDONEUS_CACHE_DIR:-$PWD/.idoneus-cache}"
```

## 1. Profile hardware

```bash
idoneus profile --gpu rtx_4090
```

Exit **0** — shows vendored RTX 4090 (24 GB VRAM). Without `--gpu`, the probe stub
exits **4** (environment not ready).

## 2. Recommend ranked configs

```bash
idoneus recommend --gpu rtx_4090 --task coding --context 16384 --model-family qwen
```

Exit **0** — top-3 with VRAM ranges, confidence labels, verdict, and reasoned
rejections. Natural language (`--text …`) needs a configured LLM; flags are the offline
path.

To enable natural-language parsing through local Ollama:

```bash
export IDONEUS_LLM=ollama
export IDONEUS_LLM_MODEL=qwen2.5-coder:7b
idoneus recommend --gpu rtx_4090 --text "fast qwen coding model at 16k context"
```

The LLM only extracts structured constraints; the deterministic rule engine still
decides fit and rank. If the LLM is missing or returns invalid JSON, the command asks
for flags instead of guessing.

Saved run configs can supply hardware/workload defaults:

```bash
idoneus recommend --config examples/rtx4090-qwen14b-awq.yaml --task coding
```

## 2a. Apple Silicon profile + recommend

On a supported M-series Mac, `profile` probes the chip name and unified memory, then
maps it through `wedge.yaml` Apple rules:

```bash
idoneus profile
```

Exit **0** on supported profiles such as `m2_pro_16gb`, `m3_pro_18gb`,
`m3_max_36gb`, and `m3_max_48gb`. Output says **unified memory**, not VRAM. Unknown
chip/memory combinations exit **4** and ask for explicit hardware instead of guessing.

For an offline vendored Apple profile:

```bash
idoneus recommend --gpu m3_max_36gb --task coding --context 16384 --model-family qwen
```

Exit **0** — top configs route through Ollama / llama.cpp only. vLLM candidates are
rejected by the deterministic CUDA rule (`gpu_required_absent`), and memory ranges are
labeled as unified-memory estimates.

## 3. Doctor a chosen config

```bash
idoneus doctor --config examples/rtx4090-qwen14b-awq.yaml
```

Exit **0** for this clean 4090 pick. For a blocking risk:

```bash
idoneus doctor --config examples/rtx3060-qwen14b-gguf-ollama.yaml
```

Exit **2** — context-OOM under concurrency, distinct from RAM-offload warnings.

Unknown model metadata exits **3** (not a guess):

```bash
# inline YAML with an uncurated model_id → exit 3
```

## 4. Calibrate from stored measurements

`calibrate` learns a coarse scalar from **already-measured** rows in SQLite. It does
not auto-run benchmarks yet (that needs a runner).

Seed two measured rows (offline synthetic peaks — same pattern as the test suite):

```python
from pathlib import Path
from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility.memory import estimate_total
from idoneus.core.metadata.loader import load_model
from idoneus.core.schemas import BenchmarkRow

store = BenchmarkStore()  # uses IDONEUS_DATA_DIR

def row(model_id, quant, ctx, factor=1.12):
    raw = estimate_total(load_model(model_id), quant, Runtime.VLLM, ctx).point_gib
    return BenchmarkRow(
        model_id=model_id, quantization=quant, runtime=Runtime.VLLM,
        hardware_id="rtx_4090", context_tokens=ctx, output_tokens=256,
        peak_vram_gb=raw * factor, measured_at="2026-06-20T12:00:00Z",
    )

store.append_benchmark(row("qwen2.5-coder-14b", Quantization.AWQ_4BIT, 4096))
store.append_benchmark(row("deepseek-r1-distill-qwen-7b", Quantization.AWQ_4BIT, 4096))
store.close()
```

Then:

```bash
idoneus calibrate --gpu rtx_4090
```

Exit **0** — prints `correction_factor`, scope, and sample count. Without seeded rows,
exit **4**.

## 5. Recommend again (tighter ranges)

```bash
idoneus recommend --gpu rtx_4090 --task coding --context 16384 --model-family qwen
```

Exit **0** — assumptions note calibrated memory; ranges are scaled by the learned
factor. Confidence stays `estimated` until a row matches exactly.

## 6. Benchmark one config

```bash
idoneus benchmark --config examples/rtx4090-qwen14b-awq.yaml
```

Exit **4** today — no real runner wired (`NullMeasurer`). When a runner exists, this
appends a `measured` row and future recommends upgrade confidence for that config.

## 7. Audited report

```bash
idoneus recommend --gpu rtx_4090 --task coding --context 16384 --model-family qwen \
  --json > /tmp/rec.json
idoneus report --config examples/rtx4090-qwen14b-awq.yaml --format md --output /tmp/report.md
```

Exit **0** — report passes the auditor before write (`unsupported_claim_rate = 0`,
`report_factuality = 0`).

## Live testing commands

When Ollama is running and an NVIDIA GPU in the wedge is present:

```bash
export IDONEUS_MEASURER=ollama
ollama pull qwen2.5-coder:7b

idoneus test env
idoneus test probe
idoneus test benchmark --config examples/calibrate/qwen7b-ollama-4k.yaml
idoneus test calibrate --gpu rtx_4090
idoneus test suite --offline
```

Production equivalents:

```bash
idoneus profile                                    # nvidia-smi auto-probe
idoneus benchmark --config … --measurer ollama
idoneus calibrate --gpu rtx_4090 --run --measurer ollama
```

Default measurer is `null` (exit 4, no fabricated rows). Set `IDONEUS_MEASURER=ollama`
or pass `--measurer ollama`. Override the Ollama tag with `IDONEUS_OLLAMA_MODEL`.

For vLLM, provide an external benchmark command that prints one JSON object:

```bash
export IDONEUS_MEASURER=vllm
export IDONEUS_VLLM_BENCH_CMD='your-vllm-bench --model {model_id} --ctx {context_tokens}'
idoneus benchmark --config examples/rtx4090-qwen14b-awq.yaml --measurer vllm
```

Expected JSON fields are `ttft_ms`, `tokens_per_sec`, `peak_vram_gb`, and optional
`peak_ram_gb`. If the command is missing or malformed, Idoneus exits **4**.

## Eval gates

All `Evaluation.md` §3 cases are tracked in `tests/test_eval_gates.py` and run in CI.
Hard gates on generated reports are enforced in `tests/test_auditor.py`.
