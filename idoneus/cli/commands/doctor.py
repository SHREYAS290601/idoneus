"""``idoneus doctor`` — operational risk diagnosis for a chosen config (CLI_Design §3)."""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.doctor.engine import diagnose
from ..app import ExitCode, app
from ..config import load_run_config
from ..format import format_doctor, to_json


@app.command()
def doctor(
    config: Path = typer.Option(..., "--config", help="RunConfig YAML/JSON path"),
    json_: bool = typer.Option(False, "--json"),
) -> None:
    """Diagnose load / context-OOM / concurrency / offload / runtime-mismatch risks."""
    try:
        cfg = load_run_config(config)
    except (OSError, ValueError) as exc:
        typer.echo(f"could not load config: {exc}", err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    model = cfg.resolve_model()
    if model is None:
        typer.echo(f"unknown model metadata: {cfg.model_id!r}", err=True)
        raise typer.Exit(ExitCode.UNKNOWN)

    hardware = cfg.resolve_hardware()
    if hardware is None:
        typer.echo("could not resolve hardware from config", err=True)
        raise typer.Exit(ExitCode.USAGE)

    result = diagnose(model, cfg.quant, cfg.runtime, hardware, cfg.context_tokens,
                      cfg.batch_size if cfg.batch_size > 1 else 4)

    typer.echo(to_json(result) if json_ else format_doctor(result))
    if result.blocking:
        raise typer.Exit(ExitCode.NO_FEASIBLE)
