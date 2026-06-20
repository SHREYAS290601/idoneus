"""CLI: doctor + compare commands via CliRunner (offline, isolated dirs)."""

import json

import pytest
import yaml
from typer.testing import CliRunner

from idoneus.cli.app import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))


def _write(tmp_path, name, **cfg):
    base = {
        "model_id": "qwen2.5-coder-14b", "quant": "AWQ-4bit", "runtime": "vLLM",
        "hardware_id": "rtx_4090", "context_tokens": 16384,
    }
    base.update(cfg)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(base))
    return path


# --------------------------------- doctor -----------------------------------
def test_doctor_clean_config_exits_0(tmp_path):
    cfg = _write(tmp_path, "ok.yaml", hardware_id="rtx_4090", context_tokens=4096)
    res = runner.invoke(app, ["doctor", "--config", str(cfg)])
    assert res.exit_code == 0
    assert "load:" in res.stdout


def test_doctor_blocking_risk_exits_2(tmp_path):
    # 14B GGUF-Q4 on Ollama on a 12 GiB 3060 at 32k -> context-OOM fail (blocking).
    cfg = _write(tmp_path, "bad.yaml", quant="GGUF-Q4", runtime="Ollama",
                 hardware_id="rtx_3060", context_tokens=32768)
    res = runner.invoke(app, ["doctor", "--config", str(cfg)])
    assert res.exit_code == 2
    assert "blocking risk" in res.stdout


def test_doctor_unknown_model_exits_3(tmp_path):
    cfg = _write(tmp_path, "unk.yaml", model_id="mixtral-8x7b")
    res = runner.invoke(app, ["doctor", "--config", str(cfg)])
    assert res.exit_code == 3


def test_doctor_json(tmp_path):
    cfg = _write(tmp_path, "ok.yaml", context_tokens=4096)
    res = runner.invoke(app, ["doctor", "--config", str(cfg), "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["findings"]


def test_doctor_missing_file_exits_1(tmp_path):
    res = runner.invoke(app, ["doctor", "--config", str(tmp_path / "nope.yaml")])
    assert res.exit_code == 1


# --------------------------------- compare ----------------------------------
def test_compare_two_configs(tmp_path):
    a = _write(tmp_path, "a.yaml", quant="AWQ-4bit", runtime="vLLM")
    b = _write(tmp_path, "b.yaml", quant="GGUF-Q4", runtime="Ollama")
    res = runner.invoke(app, ["compare", str(a), str(b)])
    assert res.exit_code == 0
    assert "fit" in res.stdout
    assert "qwen2.5-coder-14b" in res.stdout
    assert res.stdout.count("vLLM") >= 1


def test_compare_needs_two(tmp_path):
    a = _write(tmp_path, "a.yaml")
    res = runner.invoke(app, ["compare", str(a)])
    assert res.exit_code == 1
