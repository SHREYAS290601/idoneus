"""``idoneus benchmark`` — measure one config and append evidence (CLI_Design.md §3)."""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.benchmark.measure import MeasurementUnavailable
from ...core.benchmark.store import BenchmarkStore
from ..app import ExitCode, app
from ..benchmark_run import execute_benchmark, format_benchmark_result
from ..runtime.measurer import resolve_measurer


@app.command()
def benchmark(
    config: Path = typer.Option(..., "--config", help="RunConfig YAML/JSON path"),
    context: int | None = typer.Option(None, "--context"),
    output_tokens: int | None = typer.Option(None, "--output-tokens"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
    measurer: str | None = typer.Option(
        None,
        "--measurer",
        help="null | ollama | vllm (default: IDONEUS_MEASURER or null)",
    ),
) -> None:
    """Measure a config and append a measured row to the store."""
    try:
        resolve_measurer(measurer)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    store = BenchmarkStore()
    try:
        row_id = execute_benchmark(
            config,
            resolve_measurer(measurer),
            store,
            context=context,
            output_tokens=output_tokens,
            batch_size=batch_size,
        )
    except MeasurementUnavailable as exc:
        store.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc
    except (OSError, ValueError) as exc:
        store.close()
        typer.echo(f"could not load config: {exc}", err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    store.close()
    typer.echo(format_benchmark_result(row_id))
