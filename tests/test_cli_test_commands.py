"""CLI: idoneus test * integration commands."""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from idoneus.cli.app import app
from idoneus.core.enums import DataSource
from idoneus.core.schemas import HardwareProfile

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))


def test_test_env_fails_without_gpu_or_ollama():
    with patch("idoneus.cli.commands.test.probe_local_hardware", return_value=None):
        with patch("idoneus.cli.commands.test.ollama_reachable", return_value=False):
            res = runner.invoke(app, ["test", "env"])
    assert res.exit_code == 4
    assert "gpu probe" in res.stdout
    assert "ollama" in res.stdout.lower()


def test_test_env_passes_when_probe_and_ollama_ok():
    hw = HardwareProfile(
        hardware_id="rtx_4090",
        name="RTX 4090",
        vram_gb=24,
        ram_gb=64,
        cuda=True,
        hardware_class="consumer_gpu",
        source=DataSource.PROBED,
    )
    with patch("idoneus.cli.commands.test.probe_local_hardware", return_value=hw):
        with patch("idoneus.cli.commands.test.ollama_reachable", return_value=True):
            res = runner.invoke(app, ["test", "env"])
    assert res.exit_code == 0
    assert "rtx_4090" in res.stdout


def test_test_probe_exits_4_without_gpu():
    with patch("idoneus.cli.commands.test.probe_hardware", return_value=None):
        res = runner.invoke(app, ["test", "probe"])
    assert res.exit_code == 4


def test_test_suite_offline_runs_pytest():
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        res = runner.invoke(app, ["test", "suite", "--offline"])
    assert res.exit_code == 0
    assert run.called
