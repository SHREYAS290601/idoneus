"""``idoneus calibrate`` — learn this machine's correction factor (CLI_Design.md §3)."""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.benchmark.measure import MeasurementUnavailable
from ...core.benchmark.store import BenchmarkStore
from ...core.calibrate.engine import CalibrationError
from ...core.calibrate.engine import calibrate as run_calibrate
from ..app import ExitCode, app
from ..benchmark_run import execute_benchmark
from ..runtime.measurer import resolve_measurer

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CALIBRATE_CONFIGS = (
    _REPO_ROOT / "examples" / "calibrate" / "qwen7b-ollama-4k.yaml",
    _REPO_ROOT / "examples" / "calibrate" / "deepseek7b-ollama-4k.yaml",
)


@app.command()
def calibrate(
    gpu: str = typer.Option(..., "--gpu", help="hardware id to calibrate (e.g. rtx_4090)"),
    configs: list[Path] | None = typer.Option(
        None,
        "--config",
        help="RunConfig(s) to benchmark before calibrating (repeatable)",
    ),
    run: bool = typer.Option(
        False,
        "--run",
        help="benchmark configs first (needs a live measurer such as ollama or vllm)",
    ),
    measurer: str | None = typer.Option(
        None,
        "--measurer",
        help="null | ollama | vllm (default: IDONEUS_MEASURER or null)",
    ),
) -> None:
    """Learn a per-machine correction factor from stored measured rows."""
    try:
        active = resolve_measurer(measurer)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    store = BenchmarkStore()
    ran: list[Path] = []

    if run:
        ran = list(configs or [p for p in _DEFAULT_CALIBRATE_CONFIGS if p.is_file()])
        if not ran:
            store.close()
            typer.echo(
                "no calibrate configs found; pass --config or add examples/calibrate/*.yaml",
                err=True,
            )
            raise typer.Exit(ExitCode.USAGE)
        for path in ran:
            typer.echo(f"benchmarking {path.name} …")
            try:
                execute_benchmark(path, active, store)
            except MeasurementUnavailable as exc:
                store.close()
                typer.echo(str(exc), err=True)
                raise typer.Exit(ExitCode.ENVIRONMENT) from exc
            except (OSError, ValueError) as exc:
                store.close()
                typer.echo(f"benchmark failed for {path}: {exc}", err=True)
                raise typer.Exit(ExitCode.USAGE) from exc

    try:
        cal = run_calibrate(store, gpu)
    except CalibrationError as exc:
        store.close()
        typer.echo(str(exc), err=True)
        typer.echo(
            "run `idoneus benchmark` or `idoneus calibrate --run --measurer ollama` first",
            err=True,
        )
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc
    store.close()

    prefix = f"Ran {len(ran)} config(s). " if run else ""
    typer.echo(
        f"{prefix}learned correction_factor={cal.correction_factor:.3f} "
        f"(scope={cal.scope}, n={cal.n_samples}). {cal.notes}"
    )
