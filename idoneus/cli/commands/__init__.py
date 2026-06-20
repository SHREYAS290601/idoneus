"""CLI command modules. Importing this package registers every command on ``app``."""

from __future__ import annotations

from . import (  # noqa: F401  (registers @app.command on import)
    benchmark,
    calibrate,
    compare,
    data,
    doctor,
    profile,
    recommend,
    report,
    test,
)
