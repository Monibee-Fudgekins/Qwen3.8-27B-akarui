"""Tests for the Kaggle auth adapter (scripts/kaggle_auth.py).

Covers the token-format translation and the cross-step persistence:
a credential configured in one GitHub Actions step must survive into
later steps, or the Kaggle CLI in those steps fails with
"Authentication required" (Check runs #7/#8, 2026-11-25).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import kaggle_auth


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch):
    """Point ~/.kaggle at a temp dir and clear Kaggle env vars."""
    home = tmp_path / "home"
    home.mkdir()
    kaggle_dir = home / ".kaggle"
    monkeypatch.setattr(kaggle_auth, "KAGGLE_CONFIG_DIR", kaggle_dir)
    monkeypatch.setattr(
        kaggle_auth, "KAGGLE_JSON_PATH", kaggle_dir / "kaggle.json"
    )
    for var in (
        "KAGGLE_TOKEN",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "KAGGLE_API_TOKEN",
        "GITHUB_ENV",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def _env_file(tmp_path: Path, monkeypatch) -> Path:
    env_path = tmp_path / "github_env"
    env_path.write_text("")
    monkeypatch.setenv("GITHUB_ENV", str(env_path))
    return env_path


def test_json_token_writes_kaggle_json_and_persists(
    isolated_home: Path, monkeypatch
):
    token = json.dumps({"username": "alice", "key": "secret-key"})
    monkeypatch.setenv("KAGGLE_TOKEN", token)
    env_path = _env_file(isolated_home, monkeypatch)

    result = kaggle_auth.configure_kaggle_auth()

    assert result["method"] == "kaggle_json"
    written = json.loads(
        (isolated_home / "home" / ".kaggle" / "kaggle.json").read_text()
    )
    assert written == {"username": "alice", "key": "secret-key"}
    assert os.environ["KAGGLE_USERNAME"] == "alice"
    assert os.environ["KAGGLE_KEY"] == "secret-key"
    persisted = dict(
        line.split("=", 1)
        for line in env_path.read_text().splitlines()
    )
    assert persisted == {
        "KAGGLE_USERNAME": "alice",
        "KAGGLE_KEY": "secret-key",
    }


def test_colon_token_splits_into_username_key_and_persists(
    isolated_home: Path, monkeypatch
):
    monkeypatch.setenv("KAGGLE_TOKEN", "bob:hunter2")
    env_path = _env_file(isolated_home, monkeypatch)

    result = kaggle_auth.configure_kaggle_auth()

    assert result["method"] == "username_key"
    written = json.loads(
        (isolated_home / "home" / ".kaggle" / "kaggle.json").read_text()
    )
    assert written == {"username": "bob", "key": "hunter2"}
    assert os.environ["KAGGLE_USERNAME"] == "bob"
    assert os.environ["KAGGLE_KEY"] == "hunter2"
    persisted = dict(
        line.split("=", 1)
        for line in env_path.read_text().splitlines()
    )
    assert persisted == {"KAGGLE_USERNAME": "bob", "KAGGLE_KEY": "hunter2"}


def test_bare_token_sets_api_token_and_persists(
    isolated_home: Path, monkeypatch
):
    monkeypatch.setenv("KAGGLE_TOKEN", "tok-abc123")
    env_path = _env_file(isolated_home, monkeypatch)

    result = kaggle_auth.configure_kaggle_auth()

    assert result["method"] == "api_token"
    assert os.environ["KAGGLE_API_TOKEN"] == "tok-abc123"
    persisted = dict(
        line.split("=", 1)
        for line in env_path.read_text().splitlines()
    )
    assert persisted == {"KAGGLE_API_TOKEN": "tok-abc123"}


def test_legacy_env_passthrough_and_persists(
    isolated_home: Path, monkeypatch
):
    monkeypatch.setenv("KAGGLE_USERNAME", "carol")
    monkeypatch.setenv("KAGGLE_KEY", "legacy-key")
    env_path = _env_file(isolated_home, monkeypatch)

    result = kaggle_auth.configure_kaggle_auth()

    assert result["method"] == "legacy_env"
    persisted = dict(
        line.split("=", 1)
        for line in env_path.read_text().splitlines()
    )
    assert persisted == {
        "KAGGLE_USERNAME": "carol",
        "KAGGLE_KEY": "legacy-key",
    }


def test_no_github_env_is_a_noop(isolated_home: Path, monkeypatch):
    # Local runs and tests have no GITHUB_ENV; configuring must still
    # work and must not raise.
    monkeypatch.setenv("KAGGLE_TOKEN", "tok-abc123")
    result = kaggle_auth.configure_kaggle_auth()
    assert result["method"] == "api_token"
    assert os.environ["KAGGLE_API_TOKEN"] == "tok-abc123"


def test_no_credential_raises(isolated_home: Path):
    with pytest.raises(RuntimeError, match="No Kaggle credential"):
        kaggle_auth.configure_kaggle_auth()


def test_malformed_json_falls_back_to_api_token(
    isolated_home: Path, monkeypatch
):
    # A token starting with "{" that is not valid JSON is a bare token,
    # not a crash.
    monkeypatch.setenv("KAGGLE_TOKEN", "{not-json")
    result = kaggle_auth.configure_kaggle_auth()
    assert result["method"] == "api_token"
    assert os.environ["KAGGLE_API_TOKEN"] == "{not-json"


def test_json_without_username_key_falls_back_to_api_token(
    isolated_home: Path, monkeypatch
):
    monkeypatch.setenv("KAGGLE_TOKEN", json.dumps({"foo": "bar"}))
    result = kaggle_auth.configure_kaggle_auth()
    assert result["method"] == "api_token"
