"""Resolve a model_id to validated metadata (Data_Model.md §5 lookup order).

MVP scope: only the vendored (authored) tier is implemented. The fetch-from-Hugging-
Face path is a documented stub that performs **no network call** this milestone; a
miss is a first-class outcome — the caller treats ``None`` as ``unknown`` metadata
(reason ``unknown_model_metadata``) rather than guessing.
"""

from __future__ import annotations

import yaml

from idoneus import paths

from ..schemas import ModelMetadata


def load_model(model_id: str) -> ModelMetadata | None:
    """Return vendored metadata for ``model_id``, or ``None`` if not curated.

    Lookup order is vendored -> (fetched cache) -> (HF fetch) -> miss. Only the first
    step exists in the MVP; the rest are deferred to Phase 4. A clean miss returns
    ``None`` and never fabricates metadata.
    """
    path = paths.MODELS_DIR / f"{model_id}.yaml"
    if not path.is_file():
        return None  # fetched cache + HF fetch are Phase 4; offline miss is honest
    data = yaml.safe_load(path.read_text())
    return ModelMetadata(**data)


def list_models() -> list[str]:
    """All vendored model ids, sorted."""
    return sorted(p.stem for p in paths.MODELS_DIR.glob("*.yaml"))
