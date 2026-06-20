"""CLI helpers: app object, RunConfig load/resolve, hardware resolution, formatting."""

import json
from unittest.mock import patch

import pytest
import yaml

from idoneus.cli.app import ExitCode, app
from idoneus.cli.config import RunConfig, load_run_config
from idoneus.cli.format import dump_structured, to_json
from idoneus.cli.hardware import probe_hardware, resolve_hardware
from idoneus.core.enums import DataSource, Quantization, Runtime


def test_exit_codes_pinned():
    assert (ExitCode.SUCCESS, ExitCode.USAGE, ExitCode.NO_FEASIBLE,
            ExitCode.UNKNOWN, ExitCode.ENVIRONMENT) == (0, 1, 2, 3, 4)


def test_app_object_exists():
    assert app.info.name == "idoneus"


# ------------------------------- hardware -----------------------------------
def test_resolve_vendored_gpu():
    hw = resolve_hardware("rtx_4090")
    assert hw is not None
    assert hw.vram_gb == 24
    assert hw.source is DataSource.VENDORED


def test_resolve_declared_gpu():
    hw = resolve_hardware("my-card", vram_gb=16.0, ram_gb=32.0, cuda=True)
    assert hw is not None
    assert hw.vram_gb == 16.0
    assert hw.source is DataSource.PROBED


def test_resolve_nothing_returns_none():
    assert resolve_hardware(None) is None


def test_probe_returns_none_without_nvidia_smi():
    with (
        patch("idoneus.core.hardware.probe._run_nvidia_smi", return_value=None),
        patch("idoneus.core.hardware.probe_apple.probe_apple_hardware", return_value=None),
    ):
        assert probe_hardware() is None


# ------------------------------- RunConfig ----------------------------------
def test_run_config_roundtrip_yaml(tmp_path):
    cfg = {
        "model_id": "qwen2.5-coder-14b",
        "quant": "AWQ-4bit",
        "runtime": "vLLM",
        "hardware_id": "rtx_4090",
        "context_tokens": 16384,
    }
    path = tmp_path / "rec.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_run_config(path)
    assert loaded.model_id == "qwen2.5-coder-14b"
    assert loaded.quant is Quantization.AWQ_4BIT
    assert loaded.runtime is Runtime.VLLM
    assert loaded.resolve_hardware().vram_gb == 24
    assert loaded.resolve_model().model_id == "qwen2.5-coder-14b"


def test_run_config_requires_some_hardware():
    with pytest.raises(ValueError):
        RunConfig(model_id="x", quant=Quantization.AWQ_4BIT, runtime=Runtime.VLLM,
                  context_tokens=4096)


def test_run_config_json(tmp_path):
    path = tmp_path / "rec.json"
    path.write_text(json.dumps({
        "model_id": "llama-3.1-8b", "quant": "GGUF-Q4", "runtime": "Ollama",
        "vram_gb": 12, "context_tokens": 4096,
    }))
    cfg = load_run_config(path)
    assert cfg.vram_gb == 12
    assert cfg.resolve_hardware().source is DataSource.PROBED


# ------------------------------- format -------------------------------------
def test_to_json_is_valid(tmp_path):
    cfg = RunConfig(model_id="llama-3.1-8b", quant=Quantization.GGUF_Q4,
                    runtime=Runtime.OLLAMA, vram_gb=12, context_tokens=4096)
    parsed = json.loads(to_json(cfg))
    assert parsed["model_id"] == "llama-3.1-8b"


def test_dump_structured_yaml():
    cfg = RunConfig(model_id="llama-3.1-8b", quant=Quantization.GGUF_Q4,
                    runtime=Runtime.OLLAMA, vram_gb=12, context_tokens=4096)
    out = dump_structured(cfg, "yaml")
    assert "model_id: llama-3.1-8b" in out


def test_dump_structured_rejects_unknown_format():
    cfg = RunConfig(model_id="llama-3.1-8b", quant=Quantization.GGUF_Q4,
                    runtime=Runtime.OLLAMA, vram_gb=12, context_tokens=4096)
    with pytest.raises(ValueError):
        dump_structured(cfg, "md")
