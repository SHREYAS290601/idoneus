"""Deterministic memory estimators (Rule_Engine.md §3). Pure, GiB, no AI/network.

    total = weight_memory + kv_cache + runtime_overhead + activation_overhead

The safety buffer is reported alongside but is applied by the classifier, not folded
into the point estimate. Every estimate carries a +/- band (the uncalibrated modeling
error) so no bare number ever leaves the engine.
"""

from __future__ import annotations

from ..enums import Quantization, Runtime
from ..schemas import Calibration, MemoryEstimate, ModelMetadata
from . import constants as c


def weight_memory_gib(params_billion: float, quant: Quantization) -> float:
    """Weight memory in GiB for ``params_billion`` parameters at ``quant``."""
    bytes_total = params_billion * 1e9 * c.BYTES_PER_PARAM[quant]
    return bytes_total / c.BYTES_PER_GIB


def kv_cache_gib(model: ModelMetadata, context_tokens: int, batch_size: int = 1) -> float:
    """KV-cache memory in GiB for the workload (Rule_Engine.md §3).

    bytes = 2 (K and V) * layers * kv_heads * head_dim * context * batch * elem_bytes
    """
    bytes_total = (
        2
        * model.layers
        * model.num_key_value_heads
        * model.head_dim
        * context_tokens
        * batch_size
        * c.KV_BYTES_PER_ELEMENT
    )
    return bytes_total / c.BYTES_PER_GIB


def estimate_total(
    model: ModelMetadata,
    quant: Quantization,
    runtime: Runtime,
    context_tokens: int,
    batch_size: int = 1,
    calibration: Calibration | None = None,
) -> MemoryEstimate:
    """Full component breakdown + +/- band for one config + workload.

    When a per-machine ``calibration`` is supplied (Rule_Engine.md §4), the learned
    scalar multiplies the modeled footprint to remove the systematic bias, and the band
    tightens (``CALIBRATED_MODELING_ERROR``) — except at long context, where a coarse
    scalar is least reliable and the WIDE uncalibrated band is kept (the caller flags it).
    The safety buffer is a fixed margin and is never scaled.
    """
    weights = weight_memory_gib(model.params_billion, quant)
    kv = kv_cache_gib(model, context_tokens, batch_size)
    runtime_overhead = c.RUNTIME_OVERHEAD_GIB[runtime]
    activation = c.ACTIVATION_FRACTION * weights

    if calibration is not None:
        factor = calibration.correction_factor
        weights *= factor
        kv *= factor
        runtime_overhead *= factor
        activation *= factor
        long_context = context_tokens > c.CALIBRATION_LONGCTX_CEILING_TOKENS
        error = c.MODELING_ERROR if long_context else c.CALIBRATED_MODELING_ERROR
        calibration_factor: float | None = factor
    else:
        error = c.MODELING_ERROR
        calibration_factor = None

    point = weights + kv + runtime_overhead + activation
    return MemoryEstimate(
        weights_gib=weights,
        kv_cache_gib=kv,
        runtime_overhead_gib=runtime_overhead,
        activation_gib=activation,
        safety_buffer_gib=c.SAFETY_BUFFER_GIB,
        point_gib=point,
        low_gib=point * (1 - error),
        high_gib=point * (1 + error),
        calibration_factor=calibration_factor,
    )
