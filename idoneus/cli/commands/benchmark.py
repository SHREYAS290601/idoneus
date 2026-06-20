"""``idoneus benchmark`` — measure one config and append evidence (CLI_Design.md §3).

Measurement is environment-bound and injected behind the ``Measurer`` seam. In the MVP
no runtime runner is wired, so ``NullMeasurer`` refuses and the command exits 4 — it
never fabricates a row (Benchmark_Schema.md §6). A real GPU runner (Phase-later) plugs
into the same flow: measure -> parse -> append.
"""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.benchmark.measure import MeasurementUnavailable, NullMeasurer
from ...core.benchmark.parser import to_benchmark_row
from ...core.benchmark.store import BenchmarkStore
from ..app import ExitCode, app
from ..config import load_run_config


@app.command()
def benchmark(
    config: Path = typer.Option(..., "--config", help="RunConfig YAML/JSON path"),
    context: int | None = typer.Option(None, "--context"),
    output_tokens: int | None = typer.Option(None, "--output-tokens"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
) -> None:
    """Measure a config and append a measured row to the store."""
    try:
        cfg = load_run_config(config)
    except (OSError, ValueError) as exc:
        typer.echo(f"could not load config: {exc}", err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    hardware = cfg.resolve_hardware()
    if hardware is None:
        typer.echo("could not resolve hardware from config", err=True)
        raise typer.Exit(ExitCode.USAGE)

    ctx = context or cfg.context_tokens
    out = output_tokens or cfg.output_tokens
    batch = batch_size or cfg.batch_size

    try:
        measurement = NullMeasurer().measure(
            cfg.model_id, cfg.quant, cfg.runtime, hardware.hardware_id, ctx, out, batch
        )
    except MeasurementUnavailable as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc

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
    store = BenchmarkStore()
    row_id = store.append_benchmark(row)
    store.close()
    typer.echo(f"recorded benchmark #{row_id} (confidence=measured)")
