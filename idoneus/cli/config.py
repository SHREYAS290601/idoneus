"""Saved run-config files for --config / --configs (CLI_Design.md §3).

``RunConfig`` is the on-disk shape of a chosen config + workload that ``doctor``,
``benchmark``, ``compare`` and ``report`` consume. It is validated like every other
external input (Pydantic), and resolves to the core's ``ModelMetadata`` /
``HardwareProfile`` via the existing loaders — the CLI adds no new facts.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..core.enums import Quantization, Runtime
from ..core.metadata.loader import load_model
from ..core.schemas import HardwareProfile, ModelMetadata
from .hardware import resolve_hardware


class RunConfig(BaseModel):
    """A chosen (model, quant, runtime, hardware, workload) loaded from YAML/JSON."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    quant: Quantization
    runtime: Runtime
    hardware_id: str | None = None
    vram_gb: float | None = Field(default=None, gt=0)
    ram_gb: float | None = Field(default=None, gt=0)
    cuda: bool = True
    context_tokens: int = Field(gt=0)
    output_tokens: int = Field(default=256, gt=0)
    batch_size: int = Field(default=1, gt=0)

    @model_validator(mode="after")
    def _need_some_hardware(self) -> RunConfig:
        if self.hardware_id is None and self.vram_gb is None:
            raise ValueError("config must specify either hardware_id or vram_gb")
        return self

    def resolve_hardware(self) -> HardwareProfile | None:
        return resolve_hardware(self.hardware_id, self.vram_gb, self.ram_gb, self.cuda)

    def resolve_model(self) -> ModelMetadata | None:
        return load_model(self.model_id)


def load_run_config(path: Path) -> RunConfig:
    """Load + validate a RunConfig from a YAML or JSON file (by extension)."""
    text = path.read_text()
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    return RunConfig(**(data or {}))
