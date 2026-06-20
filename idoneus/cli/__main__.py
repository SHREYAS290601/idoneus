"""Entrypoint: ``python -m idoneus.cli`` and the ``idoneus`` console script.

Importing ``app`` registers every command (app.py imports the commands package).
"""

from __future__ import annotations

from .app import app

if __name__ == "__main__":
    app()
