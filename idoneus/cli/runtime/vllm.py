"""vLLM-backed measurement adapter.

The vLLM CLI surface changes across releases, so Idoneus does not hard-code a brittle
benchmark invocation. Instead, users provide ``IDONEUS_VLLM_BENCH_CMD`` as a command
template that prints one JSON object with measured fields. Missing or malformed output
raises ``MeasurementUnavailable`` rather than fabricating benchmark evidence.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess

from ...core.benchmark.measure import Measurement, MeasurementUnavailable
from ...core.enums import Quantization, Runtime
from ...core.hardware.loader import load_hardware

_SUPPORTED_QUANTS = frozenset(
    {
        Quantization.FP16,
        Quantization.INT8,
        Quantization.AWQ_4BIT,
        Quantization.GPTQ_4BIT,
    }
)


class VllmMeasurer:
    """Run an externally configured vLLM benchmark command and parse JSON output."""

    def __init__(self, command_template: str | None = None, timeout_s: float | None = None):
        self.command_template = command_template or os.environ.get("IDONEUS_VLLM_BENCH_CMD")
        self.timeout_s = timeout_s or float(os.environ.get("IDONEUS_VLLM_TIMEOUT", "900"))

    def measure(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        output_tokens: int,
        batch_size: int = 1,
    ) -> Measurement:
        if runtime is not Runtime.VLLM:
            raise MeasurementUnavailable(
                f"vLLM measurer only supports runtime=vLLM (got {runtime.value})"
            )
        if quant not in _SUPPORTED_QUANTS:
            raise MeasurementUnavailable(
                f"vLLM measurer supports FP16/INT8/AWQ/GPTQ, not {quant.value}"
            )

        hardware = load_hardware(hardware_id)
        if hardware is None or not hardware.cuda:
            raise MeasurementUnavailable(
                f"vLLM measurement requires a vendored CUDA hardware profile; "
                f"got {hardware_id!r}"
            )
        if not self.command_template:
            raise MeasurementUnavailable(
                "IDONEUS_VLLM_BENCH_CMD is not configured; provide a command template "
                "that prints JSON with ttft_ms/tokens_per_sec/peak_vram_gb"
            )

        command = self.command_template.format(
            model_id=model_id,
            quant=quant.value,
            runtime=runtime.value,
            hardware_id=hardware_id,
            context_tokens=context_tokens,
            output_tokens=output_tokens,
            batch_size=batch_size,
        )
        try:
            proc = subprocess.run(
                shlex.split(command),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MeasurementUnavailable(f"vLLM benchmark command failed: {exc}") from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            raise MeasurementUnavailable(f"vLLM benchmark command failed: {detail}")

        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise MeasurementUnavailable(
                "vLLM benchmark command did not print a JSON measurement"
            ) from exc

        return Measurement(
            ttft_ms=data.get("ttft_ms"),
            tokens_per_sec=data.get("tokens_per_sec"),
            peak_vram_gb=data.get("peak_vram_gb"),
            peak_ram_gb=data.get("peak_ram_gb"),
        )
