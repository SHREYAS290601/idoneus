"""Deterministic memory estimators (Rule_Engine.md §3). Pure, GiB, no AI/network.

    total = weight_memory + kv_cache + runtime_overhead + activation_overhead

The safety buffer is reported alongside but is applied by the classifier, not folded
into the point estimate. Every estimate carries a +/- band (the uncalibrated modeling
error) so no bare number ever leaves the engine.
"""

from __future__ import annotations

from ..enums import Quantization, Runtime
from ..schemas import MemoryEstimate, ModelMetadata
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
) -> MemoryEstimate:
    """Full component breakdown + uncalibrated +/- band for one config + workload."""
    weights = weight_memory_gib(model.params_billion, quant)
    kv = kv_cache_gib(model, context_tokens, batch_size)
    runtime_overhead = c.RUNTIME_OVERHEAD_GIB[runtime.value]
    activation = c.ACTIVATION_FRACTION * weights

    point = weights + kv + runtime_overhead + activation
    return MemoryEstimate(
        weights_gib=weights,
        kv_cache_gib=kv,
        runtime_overhead_gib=runtime_overhead,
        activation_gib=activation,
        safety_buffer_gib=c.SAFETY_BUFFER_GIB,
        point_gib=point,
        low_gib=point * (1 - c.MODELING_ERROR),
        high_gib=point * (1 + c.MODELING_ERROR),
    )
