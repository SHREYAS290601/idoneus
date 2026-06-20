"""Output formatting for the CLI (CLI_Design.md §1, §4).

Same data, multiple renderings: deterministic human text by default, ``--json`` for
machines, ``--format md|json|yaml`` for documents. Honesty rules are upheld upstream
(labeled, hedged claims from the report layer); these helpers only serialize. No logic.
"""

from __future__ import annotations

import json

import yaml
from pydantic import BaseModel


def to_json(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json"), indent=2)


def to_yaml(model: BaseModel) -> str:
    return yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False).rstrip() + "\n"


def dump_structured(model: BaseModel, fmt: str) -> str:
    """Serialize a pydantic model as ``json`` or ``yaml`` (for --json / --format)."""
    if fmt == "json":
        return to_json(model)
    if fmt == "yaml":
        return to_yaml(model)
    raise ValueError(f"unsupported structured format: {fmt!r}")
