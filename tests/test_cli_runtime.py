"""CLI runtime adapters: measurer resolution and Ollama mapping."""

import json
from unittest.mock import MagicMock, patch

import pytest

from idoneus.cli.runtime.measurer import resolve_measurer
from idoneus.cli.runtime.ollama import OllamaMeasurer, ollama_model_tag, ollama_reachable
from idoneus.cli.runtime.vllm import VllmMeasurer
from idoneus.core.benchmark.measure import MeasurementUnavailable, NullMeasurer
from idoneus.core.enums import Quantization, Runtime


def test_resolve_measurer_defaults_to_null():
    assert isinstance(resolve_measurer(None), NullMeasurer)


def test_resolve_measurer_ollama():
    assert isinstance(resolve_measurer("ollama"), OllamaMeasurer)


def test_resolve_measurer_vllm():
    assert isinstance(resolve_measurer("vllm"), VllmMeasurer)


def test_resolve_measurer_unknown_raises():
    with pytest.raises(ValueError):
        resolve_measurer("bogus")


def test_ollama_model_tag_from_mapping():
    assert ollama_model_tag("qwen2.5-coder-7b") == "qwen2.5-coder:7b"


def test_ollama_reachable_checks_api_tags():
    with patch("urllib.request.urlopen") as urlopen:
        urlopen.return_value.__enter__.return_value.status = 200
        assert ollama_reachable("http://127.0.0.1:11434") is True


def test_ollama_measurer_refuses_non_ollama_runtime():
    m = OllamaMeasurer()
    with pytest.raises(MeasurementUnavailable, match="runtime=Ollama"):
        m.measure(
            "qwen2.5-coder-7b",
            Quantization.GGUF_Q4,
            Runtime.VLLM,
            "rtx_4090",
            4096,
            32,
        )


def test_vllm_measurer_refuses_non_vllm_runtime():
    m = VllmMeasurer(command_template="unused")
    with pytest.raises(MeasurementUnavailable, match="runtime=vLLM"):
        m.measure(
            "qwen2.5-coder-7b",
            Quantization.GGUF_Q4,
            Runtime.OLLAMA,
            "rtx_4090",
            4096,
            32,
        )


def test_vllm_measurer_requires_cuda_hardware():
    m = VllmMeasurer(command_template="unused")
    with pytest.raises(MeasurementUnavailable, match="CUDA"):
        m.measure(
            "qwen2.5-coder-7b",
            Quantization.AWQ_4BIT,
            Runtime.VLLM,
            "rx_7900_xtx",
            4096,
            32,
        )


def test_vllm_measurer_parses_json_command_output():
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = '{"ttft_ms": 120.0, "tokens_per_sec": 51.5, "peak_vram_gb": 9.25}\n'
    proc.stderr = ""
    with patch("subprocess.run", return_value=proc) as run:
        m = VllmMeasurer(
            command_template="bench --model {model_id} --ctx {context_tokens}",
            timeout_s=5,
        )
        meas = m.measure(
            "qwen2.5-coder-7b",
            Quantization.AWQ_4BIT,
            Runtime.VLLM,
            "rtx_4090",
            4096,
            32,
        )
    assert run.called
    assert meas.ttft_ms == 120.0
    assert meas.tokens_per_sec == 51.5
    assert meas.peak_vram_gb == 9.25


@patch("idoneus.cli.runtime.ollama.ollama_reachable", return_value=True)
@patch("idoneus.cli.runtime.ollama.peak_vram_mib", return_value=8192.0)
def test_ollama_measurer_times_streamed_generate(_peak, _reach):
    chunks = [
        json.dumps({"response": "def", "done": False}).encode() + b"\n",
        json.dumps({"response": " merge", "done": True, "eval_count": 8}).encode() + b"\n",
    ]

    mock_resp = MagicMock()
    mock_resp.__iter__.return_value = chunks

    with patch("urllib.request.urlopen", return_value=MagicMock(
        __enter__=MagicMock(return_value=mock_resp),
        __exit__=MagicMock(return_value=False),
    )):
        m = OllamaMeasurer()
        meas = m.measure(
            "qwen2.5-coder-7b",
            Quantization.GGUF_Q4,
            Runtime.OLLAMA,
            "rtx_4090",
            4096,
            32,
        )
    assert meas.ttft_ms is not None and meas.ttft_ms >= 0
    assert meas.tokens_per_sec is not None and meas.tokens_per_sec > 0
    assert meas.peak_vram_gb == 8.0
