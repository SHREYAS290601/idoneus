"""Shared benchmark execution for ``benchmark``, ``calibrate --run``, and ``test``."""

from __future__ import annotations

from pathlib import Path

from ..core.benchmark.measure import MeasurementUnavailable, Measurer
from ..core.benchmark.parser import to_benchmark_row
from ..core.benchmark.store import BenchmarkStore
from .config import load_run_config


def execute_benchmark(
    config_path: Path,
    measurer: Measurer,
    store: BenchmarkStore,
    *,
    context: int | None = None,
    output_tokens: int | None = None,
    batch_size: int | None = None,
) -> int:
    """Measure one config, append a row, and return the new row id."""
    cfg = load_run_config(config_path)
    hardware = cfg.resolve_hardware()
    if hardware is None:
        raise ValueError("could not resolve hardware from config")

    if cfg.resolve_model() is None:
        raise ValueError(f"unknown model_id in config: {cfg.model_id!r}")

    ctx = context or cfg.context_tokens
    out = output_tokens or cfg.output_tokens
    batch = batch_size or cfg.batch_size

    try:
        measurement = measurer.measure(
            cfg.model_id, cfg.quant, cfg.runtime, hardware.hardware_id, ctx, out, batch
        )
    except MeasurementUnavailable:
        raise

    row = to_benchmark_row(
        measurement,
        model_id=cfg.model_id,
        quant=cfg.quant,
        runtime=cfg.runtime,
        hardware_id=hardware.hardware_id,
        context_tokens=ctx,
        output_tokens=out,
        batch_size=batch,
    )
    return store.append_benchmark(row)


def format_benchmark_result(row_id: int) -> str:
    return f"recorded benchmark #{row_id} (confidence=measured)"
