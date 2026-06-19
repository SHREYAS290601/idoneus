# Idoneus — Benchmark Schema

Benchmark evidence is the **strongest tier** of Idoneus's data (`Data_Model.md` §1).
This document covers *what* is measured, *how*, how evidence is matched and reused,
and how it upgrades recommendation confidence. Storage (SQL tables) is defined in
`Data_Model.md` §6.4–6.5 and not repeated here.

---

## 1. What a Benchmark Captures

```text
identity   model_id · quantization · runtime · runtime_version
           · hardware_id · driver_version
workload   context_tokens · output_tokens · batch_size
results    ttft_ms · tokens_per_sec · peak_vram_gb · peak_ram_gb
provenance source = local_benchmark · confidence = measured · measured_at
```

`runtime_version` and `driver_version` are recorded because the same config measured
under a different version is a *different data point*, not a duplicate — they are part
of the identity for matching purposes.

## 2. Benchmark Procedure

```text
1. Resolve the config (model + quant + runtime) and the workload (context, output, batch).
2. Warm up (load weights, one discarded generation) so TTFT is not skewed by cold load.
3. Measure: time-to-first-token, steady-state tokens/sec, peak VRAM, peak RAM.
4. Record once, append-only. Never overwrite — re-runs are new rows.
```

Idoneus may *wrap* a runtime's own benchmark path where one exists, or drive a
controlled generation itself; either way the recorded fields are uniform so rows are
comparable.

## 3. Evidence Matching (retrieval for a candidate)

When ranking, the engine looks for evidence supporting a candidate config + workload.
Matches are graded, and the grade sets the confidence label:

```text
exact         same model · quant · runtime · hardware · context band   → measured
near          same model · quant · runtime, different hardware
              OR same everything, adjacent context band                → derived_from_similar_benchmark
none          no comparable row                                        → estimated (rules only)
```

"Context band" buckets context length (e.g. ≤4k / ≤8k / ≤16k / ≤32k) so a 15k request
can reuse a 16k measurement as `derived_from_similar_benchmark`, not as `measured`.

## 4. Confidence Upgrade Logic

```text
estimated                       rules only, no comparable evidence
derived_from_similar_benchmark  a near match exists (note what differs)
measured                        an exact match exists
```

Recording a new benchmark can upgrade a config's label on the next `recommend` run —
this is the "learn from every benchmark" loop made concrete. The upgrade is
data-driven: it happens because a matching row now exists, never because AI decided
the config is probably fine.

## 5. Calibration Derivation

`idoneus calibrate` turns a small set of measured rows into a per-machine correction
(`Data_Model.md` §6.5):

```text
for each calibration benchmark:  ratio = measured_peak_vram / raw_estimate
correction_factor = aggregate(ratios)         # MVP: mean → coarse scalar
record scope = coarse_scalar, n_samples, basis, and where it is least reliable
```

The factor adjusts future *estimates*; it never rewrites a `measured` row. It is
explicitly coarse — a scalar from chat-sized benchmarks applied to a long-context
coding config is the documented weak case, surfaced in output rather than hidden.

## 6. Honesty Constraints

- A benchmark row is the *only* way a claim earns `measured`. Estimates, however
  well-calibrated, remain `estimated`.
- No fabricated rows. If a benchmark did not run, there is no evidence — the engine
  returns `estimated` or `unknown`, never a plausible-looking number.
- Reuse is labeled honestly: a near match is `derived_from_similar_benchmark` with the
  differing dimension named (e.g. "measured on RTX 3090, you have RTX 4090").

## 7. Shared Corpus (Later)

The same schema migrates to managed libSQL (Turso) for an opt-in shared corpus,
keeping one engine end-to-end. Two rules carry over: rows remain append-only, and a
shared row's provenance is preserved (whose hardware, which versions) so reuse stays
honestly labeled across contributors. Not part of MVP.