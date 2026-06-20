"""CLI command modules. Importing this package registers every command on ``app``."""

from __future__ import annotations

from . import profile, recommend  # noqa: F401  (registers @app.command on import)
