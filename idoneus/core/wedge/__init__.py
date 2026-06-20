"""Wedge registry — canonical supported hardware, models, and probe rules."""

from .loader import (
    load_wedge,
    match_nvidia_hardware_id,
    validate_wedge,
    wedge_hardware_ids,
    wedge_model_ids,
    wedge_runtimes,
)

__all__ = [
    "load_wedge",
    "match_nvidia_hardware_id",
    "validate_wedge",
    "wedge_hardware_ids",
    "wedge_model_ids",
    "wedge_runtimes",
]
