"""Load and validate the canonical wedge (Phase 8+ expansion gate).

The wedge lists supported hardware ids, model ids, runtimes, and NVIDIA probe rules.
``recommend`` only considers wedge models; ``profile`` maps probed GPUs via wedge rules;
``idoneus data validate`` checks that authored YAML matches the wedge.
"""

from __future__ import annotations

from functools import cache
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from idoneus import paths

from ..compat.rules import load_rules
from ..enums import Runtime
from ..hardware.loader import load_hardware
from ..metadata.loader import load_model
from ..schemas import HardwareProfile, ModelMetadata


class _WedgeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NameProbeRule(_WedgeBase):
    patterns: list[str]
    hardware_id: str
    min_vram_gib: float | None = Field(default=None, ge=0)
    max_vram_gib: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _min_le_max(self) -> Self:
        if (
            self.min_vram_gib is not None
            and self.max_vram_gib is not None
            and self.min_vram_gib > self.max_vram_gib
        ):
            raise ValueError("min_vram_gib must be <= max_vram_gib")
        return self


class VramFallbackRule(_WedgeBase):
    min_gib: float = Field(ge=0)
    max_gib: float = Field(gt=0)
    hardware_id: str

    @model_validator(mode="after")
    def _min_le_max(self) -> Self:
        if self.min_gib > self.max_gib:
            raise ValueError("min_gib must be <= max_gib")
        return self


class NvidiaProbeConfig(_WedgeBase):
    name_rules: list[NameProbeRule]
    vram_fallback: list[VramFallbackRule] = Field(default_factory=list)


class AppleProbeRule(_WedgeBase):
    patterns: list[str]
    min_unified_memory_gib: float = Field(gt=0)
    max_unified_memory_gib: float = Field(gt=0)
    hardware_id: str

    @model_validator(mode="after")
    def _min_le_max(self) -> Self:
        if self.min_unified_memory_gib > self.max_unified_memory_gib:
            raise ValueError("min_unified_memory_gib must be <= max_unified_memory_gib")
        return self


class AppleProbeConfig(_WedgeBase):
    name_rules: list[AppleProbeRule] = Field(default_factory=list)


class ProbeConfig(_WedgeBase):
    nvidia: NvidiaProbeConfig
    apple: AppleProbeConfig = Field(default_factory=AppleProbeConfig)


class WedgeConfig(_WedgeBase):
    version: int = Field(ge=1)
    hardware: list[str]
    models: list[str]
    runtimes: list[str]
    probes: ProbeConfig

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if len(set(self.hardware)) != len(self.hardware):
            raise ValueError("duplicate hardware id in wedge")
        if len(set(self.models)) != len(self.models):
            raise ValueError("duplicate model id in wedge")
        return self


@cache
def load_wedge() -> WedgeConfig:
    """Load the vendored wedge definition (cached)."""
    data = yaml.safe_load(paths.WEDGE_PATH.read_text()) or {}
    return WedgeConfig(**data)


def wedge_hardware_ids() -> frozenset[str]:
    return frozenset(load_wedge().hardware)


def wedge_model_ids() -> frozenset[str]:
    return frozenset(load_wedge().models)


def wedge_runtimes() -> frozenset[str]:
    return frozenset(load_wedge().runtimes)


def match_nvidia_hardware_id(gpu_name: str, vram_mib: float) -> str | None:
    """Map an nvidia-smi reading to a wedge ``hardware_id``, or ``None`` if unsupported."""
    wedge = load_wedge()
    upper = gpu_name.upper()
    allowed = wedge_hardware_ids()
    vram_gb = vram_mib / 1024.0

    for rule in wedge.probes.nvidia.name_rules:
        if rule.hardware_id not in allowed:
            continue
        if not any(pat.upper() in upper for pat in rule.patterns):
            continue
        if rule.min_vram_gib is not None and vram_gb < rule.min_vram_gib:
            continue
        if rule.max_vram_gib is not None and vram_gb > rule.max_vram_gib:
            continue
        if rule.min_vram_gib is None and rule.max_vram_gib is None:
            return rule.hardware_id
        return rule.hardware_id

    matches: list[str] = []
    for band in wedge.probes.nvidia.vram_fallback:
        if band.hardware_id not in allowed:
            continue
        if band.min_gib <= vram_gb <= band.max_gib:
            matches.append(band.hardware_id)
    if len(matches) == 1:
        return matches[0]
    return None


def match_apple_hardware_id(chip_name: str, unified_memory_gib: float) -> str | None:
    """Map an Apple chip + unified memory reading to a wedge ``hardware_id``."""
    wedge = load_wedge()
    upper = chip_name.upper()
    allowed = wedge_hardware_ids()

    for rule in wedge.probes.apple.name_rules:
        if rule.hardware_id not in allowed:
            continue
        if not any(pat.upper() in upper for pat in rule.patterns):
            continue
        if rule.min_unified_memory_gib <= unified_memory_gib <= rule.max_unified_memory_gib:
            return rule.hardware_id
    return None


def validate_wedge() -> list[str]:
    """Return human-readable errors; empty list means the wedge is consistent."""
    errors: list[str] = []
    try:
        wedge = load_wedge()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"wedge.yaml: {exc}"]

    allowed_hw = set(wedge.hardware)
    allowed_models = set(wedge.models)
    allowed_runtimes = set(wedge.runtimes)

    for hid in wedge.hardware:
        hw: HardwareProfile | None = load_hardware(hid)
        if hw is None:
            errors.append(f"missing hardware profile: data/hardware/{hid}.yaml")

    for mid in wedge.models:
        meta: ModelMetadata | None = load_model(mid)
        if meta is None:
            errors.append(f"missing model metadata: data/models/{mid}.yaml")
            continue
        errors.extend(_validate_model_compat(mid, meta, allowed_runtimes))

    for rule in wedge.probes.nvidia.name_rules:
        if rule.hardware_id not in allowed_hw:
            errors.append(
                f"probe name_rule references unknown hardware_id {rule.hardware_id!r}"
            )
    for band in wedge.probes.nvidia.vram_fallback:
        if band.hardware_id not in allowed_hw:
            errors.append(
                f"probe vram_fallback references unknown hardware_id {band.hardware_id!r}"
            )
    for rule in wedge.probes.apple.name_rules:
        if rule.hardware_id not in allowed_hw:
            errors.append(
                f"probe apple name_rule references unknown hardware_id {rule.hardware_id!r}"
            )

    # Authored YAML outside the wedge is allowed but flagged — prevents drift.
    from ..datafiles import list_stems

    for stem in list_stems(paths.MODELS_DIR):
        if stem not in allowed_models:
            errors.append(f"model YAML {stem!r} is not listed in wedge.yaml")
    for stem in list_stems(paths.HARDWARE_DIR):
        if stem not in allowed_hw:
            errors.append(f"hardware YAML {stem!r} is not listed in wedge.yaml")

    unknown_runtimes = allowed_runtimes - {r.value for r in Runtime}
    if unknown_runtimes:
        errors.append(f"wedge runtimes unknown to enum: {sorted(unknown_runtimes)}")

    return errors


def _validate_model_compat(
    model_id: str, meta: ModelMetadata, allowed_runtimes: set[str]
) -> list[str]:
    errors: list[str] = []
    rules = load_rules()
    for quant in meta.quant_files:
        routes = [
            r
            for r in rules
            if r.quantization == quant and r.runtime.value in allowed_runtimes
        ]
        if not routes:
            errors.append(
                f"{model_id}: quant {quant.value} has no compat rule for wedge runtimes"
            )
    return errors
