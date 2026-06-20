"""``idoneus profile`` — detect/normalize local hardware (CLI_Design.md §3)."""

from __future__ import annotations

import typer

from ..app import ExitCode, app
from ..format import format_profile, to_json
from ..hardware import probe_hardware, resolve_hardware


@app.command()
def profile(
    gpu: str | None = typer.Option(None, "--gpu", help="vendored id or declared name"),
    vram: float | None = typer.Option(None, "--vram", help="declared VRAM (GiB)"),
    ram: float | None = typer.Option(None, "--ram", help="declared system RAM (GiB)"),
    json_: bool = typer.Option(False, "--json", help="emit structured JSON"),
) -> None:
    """Show a normalized hardware profile from flags, or fall back to a local probe."""
    hw = resolve_hardware(gpu, vram, ram)
    if hw is None:
        hw = probe_hardware()
    if hw is None:
        typer.echo(
            "could not detect hardware; pass --gpu (a vendored id) or --gpu/--vram",
            err=True,
        )
        raise typer.Exit(ExitCode.ENVIRONMENT)

    typer.echo(to_json(hw) if json_ else format_profile(hw))
