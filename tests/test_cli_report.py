"""CLI: report command — audited Markdown/JSON/YAML, --output, exit codes."""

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


_BASE = ["report", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384"]


def test_report_markdown_default():
    res = runner.invoke(app, _BASE)
    assert res.exit_code == 0
    assert res.stdout.startswith("# Idoneus recommendation")
    assert "`[estimated]`" in res.stdout  # inline labels visible


def test_report_json_is_valid():
    res = runner.invoke(app, [*_BASE, "--format", "json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["title"].startswith("Idoneus recommendation")
    assert payload["sections"]


def test_report_yaml_is_valid():
    res = runner.invoke(app, [*_BASE, "--format", "yaml"])
    assert res.exit_code == 0
    assert "sections:" in res.stdout
    yaml.safe_load(res.stdout)  # parses


def test_report_writes_output_file(tmp_path):
    out = tmp_path / "rec.md"
    res = runner.invoke(app, [*_BASE, "--output", str(out)])
    assert res.exit_code == 0
    assert out.exists()
    assert out.read_text().startswith("# Idoneus recommendation")


def test_report_bad_format_exits_1():
    res = runner.invoke(app, [*_BASE, "--format", "xml"])
    assert res.exit_code == 1


def test_report_requires_hardware():
    res = runner.invoke(app, ["report", "--task", "coding", "--context", "16384"])
    assert res.exit_code == 1


def test_report_passes_auditor_no_forbidden_phrasings():
    res = runner.invoke(app, _BASE)
    lower = res.stdout.lower()
    for forbidden in ("definitely", "guaranteed", "best model", "fastest"):
        assert forbidden not in lower
