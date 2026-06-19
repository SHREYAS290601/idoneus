"""Resolve a model_id to validated metadata (Data_Model.md §5 lookup order).

MVP scope: only the vendored (authored) tier is implemented. The fetch-from-Hugging-
Face path is a documented stub that performs **no network call** this milestone; a
miss is a first-class outcome — the caller treats ``None`` as ``unknown`` metadata
(reason ``unknown_model_metadata``) rather than guessing.
"""

from __future__ import annotations

from idoneus import paths

from ..datafiles import list_stems, load_one
from ..schemas import ModelMetadata


def load_model(model_id: str) -> ModelMetadata | None:
    """Return vendored metadata for ``model_id``, or ``None`` if not curated.

    Lookup order is vendored -> (fetched cache) -> (HF fetch) -> miss. Only the first
    step exists in the MVP; the rest are deferred to Phase 4. A clean miss returns
    ``None`` and never fabricates metadata.
    """
    return load_one(paths.MODELS_DIR / f"{model_id}.yaml", ModelMetadata)


def list_models() -> list[str]:
    """All vendored model ids, sorted."""
    return list_stems(paths.MODELS_DIR)
