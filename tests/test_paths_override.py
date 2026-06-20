"""Env overrides for the OS data/cache dirs (CLI/CI isolation)."""

from pathlib import Path

from idoneus import paths


def test_data_dir_honors_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    assert paths.data_dir() == Path(tmp_path / "data")
    assert paths.sqlite_path() == Path(tmp_path / "data") / "idoneus.sqlite"


def test_cache_dir_honors_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))
    assert paths.cache_dir() == Path(tmp_path / "cache")


def test_defaults_used_without_env(monkeypatch):
    monkeypatch.delenv("IDONEUS_DATA_DIR", raising=False)
    monkeypatch.delenv("IDONEUS_CACHE_DIR", raising=False)
    # Falls back to platformdirs (path contains the app name).
    assert "idoneus" in str(paths.data_dir()).lower()
    assert "idoneus" in str(paths.cache_dir()).lower()
