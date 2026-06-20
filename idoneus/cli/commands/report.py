"""``idoneus report`` — audited recommendation document (CLI_Design.md §3).

Builds a recommendation for the given constraints, renders it through the report layer,
and **runs the Auditor before emitting** (CLI_Design §3): if any claim is unsupported the
command refuses to write and exits 1. This is the hard-gate enforcement at the CLI edge.
"""

from __future__ import annotations

from pathlib import Path

import typer

from ...core.audit.auditor import audit_report
from ...core.benchmark.retriever import SqliteEvidenceProvider
from ...core.benchmark.store import BenchmarkStore
from ...core.enums import Deployment, Task
from ...core.recommend.engine import recommend as run_recommend
from ...core.report.render import build_report, to_markdown
from ..app import ExitCode, app
from ..format import dump_structured
from ..hardware import resolve_hardware
from ..inputs import constraints_from_flags

_FORMATS = ("md", "json", "yaml")


@app.command()
def report(
    gpu: str | None = typer.Option(None, "--gpu"),
    vram: float | None = typer.Option(None, "--vram"),
    ram: float | None = typer.Option(None, "--ram"),
    task: Task | None = typer.Option(None, "--task"),
    context: int | None = typer.Option(None, "--context"),
    output_tokens: int = typer.Option(256, "--output-tokens"),
    latency: float | None = typer.Option(None, "--latency"),
    model_family: str | None = typer.Option(None, "--model-family"),
    fmt: str = typer.Option("md", "--format", help="md | json | yaml"),
    output: Path | None = typer.Option(None, "--output", help="write to a file"),
) -> None:
    """Render an audited recommendation report (Markdown/JSON/YAML)."""
    if fmt not in _FORMATS:
        typer.echo(f"--format must be one of {', '.join(_FORMATS)}", err=True)
        raise typer.Exit(ExitCode.USAGE)

    hardware = resolve_hardware(gpu, vram, ram)
    if hardware is None:
        typer.echo("hardware required: pass --gpu (vendored id) or --gpu/--vram", err=True)
        raise typer.Exit(ExitCode.USAGE)

    constraints = constraints_from_flags(
        task, context, output_tokens, latency, model_family, Deployment.LOCAL
    )

    store = BenchmarkStore()
    result = run_recommend(
        constraints,
        hardware,
        evidence_provider=SqliteEvidenceProvider(store),
        calibration=store.latest_calibration(hardware.hardware_id),
    )
    store.close()

    report_model = build_report(result)

    # The Auditor is a gate: an unsupported claim must never reach the user.
    audit = audit_report(report_model)
    if not audit.clean:
        typer.echo("report blocked by auditor — unsupported claims:", err=True)
        for finding in audit.unsupported:
            typer.echo(f"  - {finding.claim.text}: {'; '.join(finding.problems)}", err=True)
        raise typer.Exit(ExitCode.USAGE)

    rendered = to_markdown(report_model) if fmt == "md" else dump_structured(report_model, fmt)

    if output is not None:
        output.write_text(rendered)
        typer.echo(f"wrote {output}")
    else:
        typer.echo(rendered)
