"""``idoneus data`` — authored data maintenance (wedge validation)."""

from __future__ import annotations

import typer

from ...core.wedge.loader import validate_wedge
from ..app import ExitCode, app

data_app = typer.Typer(
    help="Validate vendored wedge data (hardware, models, compat, probe rules).",
    no_args_is_help=True,
)
app.add_typer(data_app, name="data")


@data_app.command("validate")
def validate() -> None:
    """Check wedge.yaml against authored YAML and compatibility rules."""
    errors = validate_wedge()
    if not errors:
        typer.echo("wedge OK")
        return
    for err in errors:
        typer.echo(err, err=True)
    raise typer.Exit(ExitCode.USAGE)
