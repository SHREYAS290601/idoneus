"""Entrypoint: ``python -m idoneus.cli`` and the ``idoneus`` console script.

Importing the commands package registers every command on ``app`` (each command module
uses ``@app.command``).
"""

from __future__ import annotations

from . import commands  # noqa: F401  (import registers commands on app)
from .app import app

if __name__ == "__main__":
    app()
