"""Pydantic models for every Data_Model.md §6 schema plus the feasibility outputs.

Every external input (vendored YAML, fetched JSON, declared flags) is validated into
one of these models before the core touches it. The models are the provenance wall in
code: ``ModelMetadata.source`` and the ``revision`` cross-field rule keep authored and
fetched facts honestly labeled.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .enums import (
    ConfidenceLabel,
    DataSource,
    FitStatus,
    QualityTier,
    Quantization,
    ReasonCode,
    Runtime,
)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# §6.1 Model metadata — authored YAML and fetched JSON share this shape.
# --------------------------------------------------------------------------- #
class ModelMetadata(_Base):
    model_id: str
    family: str
    params_billion: float = Field(gt=0)
    layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    max_context_tokens: int = Field(gt=0)
    tokenizer: str
    architecture: str
    quant_files: list[Quantization]
    quality_tier: QualityTier
    source: DataSource = DataSource.VENDORED
    revision: str | None = None

    @model_validator(mode="after")
    def _check_provenance(self) -> ModelMetadata:
        # The provenance wall: vendored facts carry no revision; fetched facts must.
        if self.source == DataSource.VENDORED and self.revision is not None:
            raise ValueError("vendored metadata must not carry a revision")
        if self.source == DataSource.FETCHED and not self.revision:
            raise ValueError("fetched metadata must record the upstream revision")
        if self.source not in (DataSource.VENDORED, DataSource.FETCHED):
            raise ValueError("model metadata source must be 'vendored' or 'fetched'")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        return self

    @property
    def head_dim(self) -> int:
        """Attention head dimension = hidden_size / num_attention_heads."""
        return self.hidden_size // self.num_attention_heads


# --------------------------------------------------------------------------- #
# §6.2 Hardware profile — authored YAML or local probe.
# --------------------------------------------------------------------------- #
class HardwareProfile(_Base):
    hardware_id: str
    name: str
    vram_gb: float = Field(gt=0)  # interpreted as GiB throughout (see constants.py)
    ram_gb: float | None = None  # filled by local probe (Phase 6)
    cuda: bool
    hardware_class: str
    source: DataSource = DataSource.VENDORED

    @model_validator(mode="after")
    def _check_source(self) -> HardwareProfile:
        if self.source not in (DataSource.VENDORED, DataSource.PROBED):
            raise ValueError("hardware source must be 'vendored' or 'probed'")
        return self


# --------------------------------------------------------------------------- #
# §6.3 Compatibility rule — authored YAML only.
# --------------------------------------------------------------------------- #
class CompatRule(_Base):
    runtime: Runtime
    quantization: Quantization
    gpu_required: bool
    cpu_supported: bool
    notes: str = ""


# --------------------------------------------------------------------------- #
# §6.4 Benchmark evidence — SQLite, measured, append-only. (Schema only; the
# store lands in Phase 4.) Mirrors the SQL table in Data_Model.md §6.4.
# --------------------------------------------------------------------------- #
class BenchmarkRow(_Base):
    model_id: str
    quantization: Quantization
    runtime: Runtime
    runtime_version: str | None = None
    hardware_id: str
    driver_version: str | None = None
    context_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    batch_size: int = Field(default=1, gt=0)
    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    peak_vram_gb: float | None = None
    peak_ram_gb: float | None = None
    source: DataSource = DataSource.LOCAL_BENCHMARK
    confidence: ConfidenceLabel = ConfidenceLabel.MEASURED
    measured_at: str  # ISO 8601


# --------------------------------------------------------------------------- #
# §6.5 Calibration — SQLite, derived from local benchmarks. (Schema only.)
# --------------------------------------------------------------------------- #
class Calibration(_Base):
    hardware_id: str
    correction_factor: float = Field(gt=0)
    scope: str = "coarse_scalar"
    n_samples: int = Field(ge=0)
    basis: str | None = None
    learned_at: str
    notes: str | None = None  # where this correction is least reliable


# --------------------------------------------------------------------------- #
# Feasibility-engine outputs.
# --------------------------------------------------------------------------- #
class MemoryEstimate(_Base):
    """Component breakdown of a memory estimate, with a ± band. Unit is GiB."""

    weights_gib: float
    kv_cache_gib: float
    runtime_overhead_gib: float
    activation_gib: float
    safety_buffer_gib: float
    point_gib: float  # weights + kv + runtime_overhead + activation
    low_gib: float  # point * (1 - modeling_error)
    high_gib: float  # point * (1 + modeling_error)
    unit: str = "GiB"
    #: The per-machine correction applied to this estimate, if any (Data_Model §6.5).
    #: ``None`` means uncalibrated (raw theory). Recorded so the number's provenance is
    #: honest; it does NOT change the confidence label (only a measured row earns that).
    calibration_factor: float | None = None


class FitResult(_Base):
    """Deterministic verdict for one (model, quant, runtime, hardware, workload)."""

    status: FitStatus
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    estimate: MemoryEstimate | None = None
    available_gib: float | None = None
    confidence: ConfidenceLabel = ConfidenceLabel.ESTIMATED
    notes: str = ""

    @model_validator(mode="after")
    def _non_fit_needs_reason(self) -> FitResult:
        # Every non-`fits` result must carry a machine-readable reason (Eval §3).
        if self.status != FitStatus.FITS and not self.reason_codes:
            raise ValueError(f"status {self.status} requires at least one reason code")
        return self
