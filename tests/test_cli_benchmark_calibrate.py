"""CLI: benchmark + calibrate — honest exit 4 without a runner; calibrate from rows."""

import pytest
import yaml
from typer.testing import CliRunner

from idoneus.cli.app import app
from idoneus.core.benchmark.store import BenchmarkStore
from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility.memory import estimate_total
from idoneus.core.metadata.loader import load_model
from idoneus.core.schemas import BenchmarkRow

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))


def _config(tmp_path):
    path = tmp_path / "rec.yaml"
    path.write_text(yaml.safe_dump({
        "model_id": "qwen2.5-coder-14b", "quant": "AWQ-4bit", "runtime": "vLLM",
        "hardware_id": "rtx_4090", "context_tokens": 4096,
    }))
    return path


def _seed_measured_row():
    raw = estimate_total(load_model("qwen2.5-coder-14b"), Quantization.AWQ_4BIT,
                         Runtime.VLLM, 4096).point_gib
    store = BenchmarkStore()  # uses IDONEUS_DATA_DIR
    store.append_benchmark(BenchmarkRow(
        model_id="qwen2.5-coder-14b", quantization=Quantization.AWQ_4BIT,
        runtime=Runtime.VLLM, hardware_id="rtx_4090", context_tokens=4096,
        output_tokens=256, peak_vram_gb=raw * 1.12, measured_at="2026-06-19T12:00:00Z",
    ))
    store.close()


# -------------------------------- benchmark ----------------------------------
def test_benchmark_without_runner_exits_4(tmp_path):
    res = runner.invoke(app, ["benchmark", "--config", str(_config(tmp_path))])
    assert res.exit_code == 4
    assert "no runtime execution" in res.stderr


def test_benchmark_bad_config_exits_1(tmp_path):
    res = runner.invoke(app, ["benchmark", "--config", str(tmp_path / "nope.yaml")])
    assert res.exit_code == 1


# -------------------------------- calibrate ----------------------------------
def test_calibrate_without_rows_exits_4():
    res = runner.invoke(app, ["calibrate", "--gpu", "rtx_4090"])
    assert res.exit_code == 4
    assert "benchmark" in res.stderr


def test_calibrate_from_seeded_rows_exits_0():
    _seed_measured_row()
    res = runner.invoke(app, ["calibrate", "--gpu", "rtx_4090"])
    assert res.exit_code == 0
    assert "correction_factor=1.1" in res.stdout  # ~1.12 recovered


def test_calibrate_then_recommend_notes_calibration():
    _seed_measured_row()
    assert runner.invoke(app, ["calibrate", "--gpu", "rtx_4090"]).exit_code == 0
    res = runner.invoke(
        app, ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "4096"]
    )
    assert res.exit_code == 0
    assert "calibrated" in res.stdout
