"""Shared flag parsing for commands that take recommendation constraints.

Keeps ``recommend`` and ``report`` from duplicating the flag→constraints mapping. On bad
input it raises ``typer.Exit(USAGE)`` after printing a message — the CLI's standard
usage-error path.
"""

from __future__ import annotations

import typer
from pydantic import ValidationError

from ..core.constraints.models import RecommendationConstraints
from ..core.enums import Deployment, Task
from .app import ExitCode


def constraints_from_flags(
    task: Task | None,
    context: int | None,
    output_tokens: int = 256,
    latency: float | None = None,
    model_family: str | None = None,
    deployment: Deployment = Deployment.LOCAL,
) -> RecommendationConstraints:
    """Build validated constraints from flags, or exit 1 with a usage message."""
    if task is None or context is None:
        typer.echo("provide --task and --context", err=True)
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
