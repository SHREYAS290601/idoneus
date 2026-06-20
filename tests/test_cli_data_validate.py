"""CLI: idoneus data validate."""

from typer.testing import CliRunner

from idoneus.cli.app import app

runner = CliRunner()


def test_data_validate_exits_0():
    res = runner.invoke(app, ["data", "validate"])
    assert res.exit_code == 0
    assert "wedge OK" in res.stdout
