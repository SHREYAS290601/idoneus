# Idoneus — Data Model

> One rule governs every decision below: **data is separated by provenance, not by
> convenience.** What Idoneus *measured*, what it *copied* from upstream, and what a
> human *authored* are three different trust levels and live in three different
> places. Co-mingling them is exactly the confusion the auditor exists to catch.

---

## 1. Three Tiers by Provenance

| Tier | What | Trust | Storage | Mutable? | Disposable? |
|------|------|-------|---------|----------|-------------|
| **Authored** | compatibility rules, hardware profiles, curated wedge models | source of truth | vendored YAML in the package | versioned (git) | no — it's source code |
| **Fetched** | model metadata pulled from Hugging Face | upstream fact, copied | filesystem JSON cache | immutable per revision | yes — re-fetchable |
| **Measured** | benchmark evidence, calibration | the strongest evidence | SQLite | append-only | **no — cannot be regenerated** |

The filesystem location reinforces the wall: the fetched cache lives under the OS
**cache** dir (safe to delete), the measured DB lives under the OS **data** dir
(precious). If a user clears their cache, recommendations still work — metadata
re-fetches. If they lose the data dir, real measurements are gone for good.

## 2. What Is Actually Fetched (and What Is Not)

A common mistake is to treat all three tiers as "pulled from sources." They are not.

- **Compatibility rules** and **hardware profiles** are *authored*, not fetched. They
  ship inside the package as versioned YAML, reviewed like code.
- **Curated wedge models** (the Qwen / DeepSeek-distill / Llama set for RTX
  3060/3090/4090) also ship vendored. This covers the large majority of MVP queries
  with **zero network calls**.
- The *only* genuinely external pull is **model metadata** for models outside the
  curated set — fetched from Hugging Face on demand.

So the caching problem is narrow: it concerns fetched model metadata only.

## 3. Why Filesystem Cache, Not Redis, Not SQL

Three properties of fetched metadata settle the choice:

1. **Immutable per revision.** `qwen-14b`'s config does not change for a given commit
   hash. Key the cache by `model_id@revision` and entries are correct forever — no
   TTL, no staleness logic, no ETag dance. Cache invalidation, the hard part,
   disappears.
2. **Access is key-value, not relational.** Idoneus loads a handful of candidate
   models by id and runs math; it never joins or filters across the metadata corpus.
   SQL buys nothing here.
3. **No server, no concurrency, no hot data.** Idoneus is a local CLI; the process
   exits after each command. An in-memory store (Redis/Memcached) would die exactly
   when persistence is wanted, and adds an ops dependency for a single-user tool.

Plain JSON files are also **human-inspectable** — you can open the exact file that
drove a recommendation, which fits the honesty ethos.

Practical note: let `huggingface_hub` handle the raw download (it already maintains
`~/.cache/huggingface` with revision pinning and conditional requests). Idoneus
caches only its **normalized extract** — the narrow fields it computes on — so the
on-disk shape is stable even if upstream file layouts change.

## 4. Directory Layout

```text
# Vendored in the package (git, source of truth)
idoneus/
  data/
    models/                 qwen-14b.yaml, deepseek-7b.yaml, llama-8b.yaml, ...
    hardware/               rtx_3060.yaml, rtx_3090.yaml, rtx_4090.yaml, ...
    compat/                 runtime_quant.yaml

# OS cache dir  (platformdirs.user_cache_dir) — disposable, re-fetchable
~/.cache/idoneus/
  models/
    qwen-32b@a1b2c3d.json   normalized fetched metadata, keyed by model_id@revision

# OS data dir  (platformdirs.user_data_dir) — precious, never auto-deleted
~/.local/share/idoneus/
  idoneus.sqlite            measured benchmarks + calibration
```

Use `platformdirs` so paths resolve correctly on Linux, macOS, and Windows. Never put
the SQLite file in the cache dir.

## 5. Lookup Order (resolving a model_id)

```text
1. vendored YAML            (authored, fastest, offline)   →  source = "vendored"
2. fetched JSON cache       (model_id@revision present)    →  source = "fetched"
3. huggingface_hub fetch    → normalize → write cache       →  source = "fetched"
4. miss / no network        → metadata "unknown"            →  feasibility = unknown
```

A clean miss is a first-class outcome: the feasibility engine returns `unknown` with
reason `unknown_model_metadata` rather than guessing.

## 6. Schemas

### 6.1 Model metadata — *authored YAML* and *fetched JSON*

Same shape regardless of source; the `source` field records provenance.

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
  "tokenizer": "qwen",
  "architecture": "qwen2",
  "quant_files": ["AWQ-4bit", "GPTQ-4bit", "GGUF-Q4", "GGUF-Q5"],
  "quality_tier": "strong-coding",
  "source": "vendored",          // vendored | fetched
  "revision": null               // commit hash when source = fetched
}
```

### 6.2 Hardware profile — *authored YAML* or *local probe*

```json
{
  "hardware_id": "rtx_4090",
  "name": "RTX 4090",
  "vram_gb": 24,
  "ram_gb": null,                // filled by local probe
  "cuda": true,
  "hardware_class": "consumer_gpu",
  "source": "vendored"           // vendored | probed
}
```

### 6.3 Compatibility rule — *authored YAML only*

```json
{
  "runtime": "vLLM",
  "quantization": "AWQ-4bit",
  "gpu_required": true,
  "cpu_supported": false,
  "notes": "GPU-serving path for supported AWQ models"
}
```

### 6.4 Benchmark evidence — *SQLite, measured, append-only*

```sql
CREATE TABLE benchmark (
  id              INTEGER PRIMARY KEY,
  model_id        TEXT    NOT NULL,
  quantization    TEXT    NOT NULL,
  runtime         TEXT    NOT NULL,
  runtime_version TEXT,                 -- results shift across versions
  hardware_id     TEXT    NOT NULL,
  driver_version  TEXT,                 -- and across drivers
  context_tokens  INTEGER NOT NULL,
  output_tokens   INTEGER NOT NULL,
  batch_size      INTEGER NOT NULL DEFAULT 1,
  ttft_ms         REAL,
  tokens_per_sec  REAL,
  peak_vram_gb    REAL,
  peak_ram_gb     REAL,
  source          TEXT    NOT NULL DEFAULT 'local_benchmark',
  confidence      TEXT    NOT NULL DEFAULT 'measured',
  measured_at     TEXT    NOT NULL      -- ISO 8601
);

-- the hot path: retrieve evidence matching a candidate config + workload
CREATE INDEX idx_benchmark_match
  ON benchmark (model_id, quantization, runtime, hardware_id, context_tokens);
```

### 6.5 Calibration — *SQLite, derived from local benchmarks*

```sql
CREATE TABLE calibration (
  id               INTEGER PRIMARY KEY,
  hardware_id      TEXT    NOT NULL,
  correction_factor REAL   NOT NULL,    -- e.g. 1.12 = estimates run ~12% low
  scope            TEXT    NOT NULL DEFAULT 'coarse_scalar',
  n_samples        INTEGER NOT NULL,
  basis            TEXT,                 -- configs the factor was learned from
  learned_at       TEXT    NOT NULL,
  notes            TEXT                  -- where this correction is least reliable
);
```

> **Coarse-correction honesty (carried from Architecture §11):** `scope` is
> `coarse_scalar` in the MVP. A single factor learned from chat-sized benchmarks is
> least reliable when applied to long-context coding configs. The field exists so the
> reporter can say *where* the calibration is weak, not just apply it silently.
> Per-class correction (per quant / runtime / context band) is future work.

## 7. The Confidence / Provenance Wall

Two label vocabularies, never mixed:

```text
DATA SOURCE   (where a fact came from)
  vendored · fetched · probed · local_benchmark

CLAIM CONFIDENCE   (how much a recommendation claim is trusted)
  measured · estimated · derived_from_similar_benchmark
          · derived_from_general_observation · unknown
```

Fetched metadata is `source = fetched` — it is **not** `measured`. Only rows in the
benchmark table earn `measured`. Anything the feasibility engine computes from
metadata is `estimated`. The task-aware quality heuristic is
`derived_from_general_observation` until backed by evals. The reporter and auditor
read these labels directly; they are the mechanism by which Idoneus stays honest, so
no table and no cache file may blur them.

## 8. MVP → Later

- **MVP:** vendored YAML + filesystem cache + local `idoneus.sqlite`. No network
  required for the curated wedge.
- **Later (shared corpus):** the *same* SQLite schema migrates to managed libSQL
  (Turso), keeping one engine end-to-end. Fetched-metadata cache and authored YAML
  are unaffected — only the measured tier goes remote, and only if a shared corpus is
  built.