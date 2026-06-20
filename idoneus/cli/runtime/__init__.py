"""Environment-bound runtime adapters (GPU probe helpers, benchmark runners)."""

from .measurer import resolve_measurer

__all__ = ["resolve_measurer"]
