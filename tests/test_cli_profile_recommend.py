"""CLI: profile + recommend (flags, --text, --json, exit codes), via CliRunner."""

import json

import pytest
from typer.testing import CliRunner

from idoneus.cli.app import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    # Never touch the real OS data/cache dirs.
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))


# --------------------------------- profile ----------------------------------
def test_profile_vendored_gpu():
    res = runner.invoke(app, ["profile", "--gpu", "rtx_4090"])
    assert res.exit_code == 0
    assert "RTX 4090" in res.stdout
    assert "24 GB VRAM" in res.stdout


def test_profile_declared():
    res = runner.invoke(app, ["profile", "--gpu", "mine", "--vram", "16", "--ram", "32"])
    assert res.exit_code == 0
    assert "16 GB VRAM" in res.stdout


def test_profile_json():
    res = runner.invoke(app, ["profile", "--gpu", "rtx_4090", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["hardware_id"] == "rtx_4090"


def test_profile_no_hardware_exits_4():
    res = runner.invoke(app, ["profile"])
    assert res.exit_code == 4


# -------------------------------- recommend ----------------------------------
def test_recommend_flags_success():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384"],
    )
    assert res.exit_code == 0
    assert "Idoneus recommendation" in res.stdout
    assert "Verdict:" in res.stdout
    assert "confidence:" in res.stdout


def test_recommend_json_is_valid():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384",
         "--json"],
    )
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["status"] == "found"
    assert payload["top"]


def test_recommend_neutral_drops_verdict():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384",
         "--neutral"],
    )
    assert res.exit_code == 0
    assert "Verdict:" not in res.stdout


def test_recommend_none_feasible_exits_2():
    # qwen models max at 32768; 40k leaves nothing feasible.
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "40000",
         "--model-family", "qwen"],
    )
    assert res.exit_code == 2


def test_recommend_requires_hardware():
    res = runner.invoke(app, ["recommend", "--task", "coding", "--context", "16384"])
    assert res.exit_code == 1


def test_recommend_requires_task_and_context():
    res = runner.invoke(app, ["recommend", "--gpu", "rtx_4090"])
    assert res.exit_code == 1


def test_recommend_text_without_model_exits_1():
    res = runner.invoke(
        app, ["recommend", "--gpu", "rtx_4090", "--text", "fast coding model 16k"]
    )
    assert res.exit_code == 1
    assert "natural-language" in res.stderr or "flags" in res.stderr
