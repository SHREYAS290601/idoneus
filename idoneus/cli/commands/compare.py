"""``idoneus compare`` — side-by-side of candidate configs (CLI_Design.md §3)."""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.benchmark.retriever import SqliteEvidenceProvider
from ...core.benchmark.store import BenchmarkStore
from ...core.evidence.provider import EvidenceGrade
from ...core.feasibility.engine import evaluate
from ..app import ExitCode, app
from ..config import RunConfig, load_run_config
from ..format import format_compare


@app.command()
def compare(
    configs: list[Path] = typer.Argument(..., help="two or more RunConfig files"),
) -> None:
    """Align fit, estimated VRAM range, confidence, and measured? across configs."""
    if len(configs) < 2:
        typer.echo("compare needs at least two config files", err=True)
        raise typer.Exit(ExitCode.USAGE)

    store = BenchmarkStore()
    provider = SqliteEvidenceProvider(store)
    rows = []
    for path in configs:
        try:
            cfg = load_run_config(path)
        except (OSError, ValueError) as exc:
            typer.echo(f"could not load {path}: {exc}", err=True)
            store.close()
            raise typer.Exit(ExitCode.USAGE) from exc
        rows.append(_row(cfg, provider))
    store.close()

    typer.echo(format_compare(rows))


def _row(cfg: RunConfig, provider: SqliteEvidenceProvider) -> dict:
    label = f"{cfg.model_id} · {cfg.quant.value} · {cfg.runtime.value}"
    model = cfg.resolve_model()
    hardware = cfg.resolve_hardware()
    if model is None or hardware is None:
        return {"config": label, "fit": "unknown", "range": None,
                "confidence": "unknown", "measured": False}

    fit = evaluate(model, cfg.quant, cfg.runtime, hardware, cfg.context_tokens,
                   cfg.batch_size)
    evidence = provider.lookup(cfg.model_id, cfg.quant, cfg.runtime, hardware.hardware_id,
                               cfg.context_tokens, cfg.batch_size)
    rng = (
        f"{fit.estimate.low_gib:.1f}\u2013{fit.estimate.high_gib:.1f}"
        if fit.estimate is not None
        else None
    )
    return {
        "config": label,
        "fit": fit.status.value,
        "range": rng,
        "confidence": evidence.confidence.value,
        "measured": evidence.grade is EvidenceGrade.EXACT,
    }
