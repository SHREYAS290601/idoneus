"""``idoneus calibrate`` — learn this machine's correction factor (CLI_Design.md §3).

Derives a coarse-scalar calibration from the machine's already-measured rows
(Benchmark_Schema.md §5). Auto-running fresh benchmarks needs a runtime runner, which is
environment-bound; with none available the command works from stored rows and exits 4 if
there are none to learn from (rather than guessing a factor).
"""

from __future__ import annotations

import typer

from ...core.benchmark.store import BenchmarkStore
from ...core.calibrate.engine import CalibrationError
from ...core.calibrate.engine import calibrate as run_calibrate
from ..app import ExitCode, app


@app.command()
def calibrate(
    gpu: str = typer.Option(..., "--gpu", help="hardware id to calibrate (e.g. rtx_4090)"),
) -> None:
    """Learn a per-machine correction factor from stored measured rows."""
    store = BenchmarkStore()
    try:
        cal = run_calibrate(store, gpu)
    except CalibrationError as exc:
        store.close()
        typer.echo(str(exc), err=True)
        typer.echo("run `idoneus benchmark` to record measurements first", err=True)
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc
    store.close()

    typer.echo(
        f"learned correction_factor={cal.correction_factor:.3f} "
        f"(scope={cal.scope}, n={cal.n_samples}). {cal.notes}"
    )
