"""The Typer application + shared CLI vocabulary (CLI_Design.md).

The CLI is the product surface, but it is *thin*: every command parses flags, calls the
pure core, formats output, and maps the result to a stable exit code. No decisions, no
rules, no AI live here (Architecture.md §6, CLAUDE.md). Commands register themselves on
``app`` from their own modules; this file owns only the app object and the exit codes.
"""

from __future__ import annotations

from enum import IntEnum

import typer


class ExitCode(IntEnum):
    """Stable exit codes scripts can branch on (CLI_Design.md §2)."""

    SUCCESS = 0  # a usable result was produced
    USAGE = 1  # bad flags or arguments
    NO_FEASIBLE = 2  # no feasible configuration under the constraints
    UNKNOWN = 3  # insufficient metadata/evidence to decide (not a crash)
    ENVIRONMENT = 4  # profiling or benchmark execution failed


app = typer.Typer(
    name="idoneus",
    help="A CLI-first LLM inference advisor for the consumer-GPU coding wedge.",
    no_args_is_help=True,
    add_completion=False,
)

# Importing the command modules registers them on ``app`` (each uses @app.command).
# ``app`` is defined above, so the commands' ``from ..app import app`` resolves cleanly.
from . import commands  # noqa: E402, F401
