"""``idoneus recommend`` — ranked configs under the constraints (CLI_Design.md §3).

Wires the real measured tier: a SQLite-backed evidence provider and the machine's latest
calibration are pulled from the store, so a benchmarked config shows up as ``measured``
and a learned correction tightens the ranges — with no change to the core engine.
"""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.benchmark.retriever import SqliteEvidenceProvider
from ...core.benchmark.store import BenchmarkStore
from ...core.constraints.models import RecommendationConstraints
from ...core.constraints.parse import ParseStatus, parse_constraints
from ...core.enums import Deployment, Task
from ...core.recommend.engine import recommend as run_recommend
from ...core.recommend.results import RecommendationStatus
from ..app import ExitCode, app
from ..config import load_run_config
from ..format import format_recommendation, to_json
from ..hardware import resolve_hardware
from ..inputs import constraints_from_flags
from ..llm import resolve_llm_client

_STATUS_EXIT = {
    RecommendationStatus.FOUND: ExitCode.SUCCESS,
    RecommendationStatus.NONE_FEASIBLE: ExitCode.NO_FEASIBLE,
    RecommendationStatus.UNKNOWN: ExitCode.UNKNOWN,
}


@app.command()
def recommend(
    gpu: str | None = typer.Option(None, "--gpu"),
    vram: float | None = typer.Option(None, "--vram"),
    ram: float | None = typer.Option(None, "--ram"),
    task: Task | None = typer.Option(None, "--task"),
    context: int | None = typer.Option(None, "--context", help="context tokens"),
    output_tokens: int = typer.Option(256, "--output-tokens"),
    latency: float | None = typer.Option(None, "--latency", help="target seconds"),
    model_family: str | None = typer.Option(None, "--model-family"),
    deployment: Deployment = typer.Option(Deployment.LOCAL, "--deployment"),
    text: str | None = typer.Option(None, "--text", help="natural-language request"),
    config: Path | None = typer.Option(
        None,
        "--config",
        help="RunConfig YAML/JSON supplying hardware and workload defaults",
    ),
    json_: bool = typer.Option(False, "--json"),
    neutral: bool = typer.Option(False, "--neutral", help="omit the verdict line"),
    explain: bool = typer.Option(False, "--explain"),
) -> None:
    """Rank feasible configs; print top-3 + reasoned rejections + a verdict."""
    cfg = None
    if config is not None:
        try:
            cfg = load_run_config(config)
        except (OSError, ValueError) as exc:
            typer.echo(f"could not load config: {exc}", err=True)
            raise typer.Exit(ExitCode.USAGE) from exc

    hardware = cfg.resolve_hardware() if cfg is not None else resolve_hardware(gpu, vram, ram)
    if hardware is None:
        typer.echo("hardware required: pass --gpu (vendored id) or --gpu/--vram", err=True)
        raise typer.Exit(ExitCode.USAGE)

    constraints = _build_constraints(
        text,
        task,
        context,
        output_tokens,
        latency,
        model_family,
        deployment,
        cfg,
    )

    store = BenchmarkStore()
    result = run_recommend(
        constraints,
        hardware,
        evidence_provider=SqliteEvidenceProvider(store),
        calibration=store.latest_calibration(hardware.hardware_id),
    )
    store.close()

    if json_:
        typer.echo(to_json(result))
    else:
        typer.echo(format_recommendation(result, neutral=neutral, explain=explain))

    exit_code = _STATUS_EXIT[result.status]
    if exit_code is not ExitCode.SUCCESS:
        raise typer.Exit(exit_code)


def _build_constraints(
    text: str | None,
    task: Task | None,
    context: int | None,
    output_tokens: int,
    latency: float | None,
    model_family: str | None,
    deployment: Deployment,
    cfg,
) -> RecommendationConstraints:
    if text is not None:
        try:
            llm = resolve_llm_client()
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(ExitCode.USAGE) from exc
        parsed = parse_constraints(text, llm)
        if parsed.status is ParseStatus.NEEDS_CLARIFICATION:
            typer.echo(parsed.clarifying_question, err=True)
            typer.echo(
                "natural-language parsing needs a configured model; use flags instead",
                err=True,
            )
            raise typer.Exit(ExitCode.USAGE)
        return parsed.constraints  # type: ignore[return-value]

    if cfg is not None:
        model = cfg.resolve_model()
        family = model_family
        if family is None and model is not None:
            family = model.family
        return constraints_from_flags(
            task,
            context or cfg.context_tokens,
            output_tokens if output_tokens != 256 else cfg.output_tokens,
            latency,
            family,
            deployment,
        ).model_copy(update={"batch_size": cfg.batch_size})

    return constraints_from_flags(
        task, context, output_tokens, latency, model_family, deployment
    )
