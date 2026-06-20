"""``idoneus recommend`` — ranked configs under the constraints (CLI_Design.md §3).

Wires the real measured tier: a SQLite-backed evidence provider and the machine's latest
calibration are pulled from the store, so a benchmarked config shows up as ``measured``
and a learned correction tightens the ranges — with no change to the core engine.
"""

from __future__ import annotations

import typer
from pydantic import ValidationError

from ...core.ai.client import NullLLMClient
from ...core.benchmark.retriever import SqliteEvidenceProvider
from ...core.benchmark.store import BenchmarkStore
from ...core.constraints.models import RecommendationConstraints
from ...core.constraints.parse import ParseStatus, parse_constraints
from ...core.enums import Deployment, Task
from ...core.recommend.engine import recommend as run_recommend
from ...core.recommend.results import RecommendationStatus
from ..app import ExitCode, app
from ..format import format_recommendation, to_json
from ..hardware import resolve_hardware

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
    json_: bool = typer.Option(False, "--json"),
    neutral: bool = typer.Option(False, "--neutral", help="omit the verdict line"),
    explain: bool = typer.Option(False, "--explain"),
) -> None:
    """Rank feasible configs; print top-3 + reasoned rejections + a verdict."""
    hardware = resolve_hardware(gpu, vram, ram)
    if hardware is None:
        typer.echo("hardware required: pass --gpu (vendored id) or --gpu/--vram", err=True)
        raise typer.Exit(ExitCode.USAGE)

    constraints = _build_constraints(
        text, task, context, output_tokens, latency, model_family, deployment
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
) -> RecommendationConstraints:
    if text is not None:
        parsed = parse_constraints(text, NullLLMClient())
        if parsed.status is ParseStatus.NEEDS_CLARIFICATION:
            typer.echo(parsed.clarifying_question, err=True)
            typer.echo(
                "natural-language parsing needs a configured model; use flags instead",
                err=True,
            )
            raise typer.Exit(ExitCode.USAGE)
        return parsed.constraints  # type: ignore[return-value]

    if task is None or context is None:
        typer.echo("provide --task and --context (or --text)", err=True)
        raise typer.Exit(ExitCode.USAGE)
    try:
        return RecommendationConstraints(
            task=task,
            context_tokens=context,
            output_tokens=output_tokens,
            latency_target_s=latency,
            model_family=model_family,
            deployment=deployment,
        )
    except ValidationError as exc:
        typer.echo(f"invalid constraints: {exc}", err=True)
        raise typer.Exit(ExitCode.USAGE) from exc
