"""Tests for the diagnose fallback to the candidate-mode train kernel.

The workflow always passes ``--notebook-dir kernels/eval``, but in
candidate mode only the train kernel (kernels/sft) is packaged, so the
eval metadata is missing and the script used to exit 1 having
diagnosed nothing (Dec 9 run #14: the step printed only
"error: kernels/eval/kernel-metadata.json not found"). The script now
falls back to kernels/sft.

Runs without torch/transformers/GPU and without network. The Kaggle
API client is faked in sys.modules; ``configure_kaggle_auth`` is
monkeypatched.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

import diagnose_kernel_push


class _FakeResult:
    error = None
    url = "https://www.kaggle.com/code/monibeefudgekins/akarui-sft-training"
    versionNumber = 4


class _FakeApi:
    pushed_dirs: list[str] = []

    def authenticate(self) -> None:
        pass

    def kernels_push(self, notebook_dir: str) -> _FakeResult:
        _FakeApi.pushed_dirs.append(notebook_dir)
        return _FakeResult()


def _install_fake_kaggle(monkeypatch) -> None:
    kaggle = types.ModuleType("kaggle")
    kaggle_api = types.ModuleType("kaggle.api")
    kaggle_api_ext = types.ModuleType("kaggle.api.kaggle_api_extended")
    kaggle_api_ext.KaggleApi = _FakeApi
    kaggle.api = kaggle_api
    kaggle_api.kaggle_api_extended = kaggle_api_ext
    monkeypatch.setitem(sys.modules, "kaggle", kaggle)
    monkeypatch.setitem(sys.modules, "kaggle.api", kaggle_api)
    monkeypatch.setitem(
        sys.modules, "kaggle.api.kaggle_api_extended", kaggle_api_ext
    )
    monkeypatch.setattr(
        diagnose_kernel_push, "configure_kaggle_auth",
        lambda: {"method": "test"},
    )


def _write_meta(path: Path, kernel_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": kernel_id, "title": "akarui",
                                "kernel_type": "notebook",
                                "code_file": "05_sft_training.ipynb"}))


def test_missing_eval_meta_falls_back_to_sft(tmp_path: Path, monkeypatch, capsys):
    # Candidate mode: kernels/eval was never packaged (no dir at all),
    # kernels/sft is the kernel that actually failed.
    _write_meta(tmp_path / "kernels" / "sft" / "kernel-metadata.json",
                "monibeefudgekins/akarui-sft-training")
    _install_fake_kaggle(monkeypatch)
    _FakeApi.pushed_dirs.clear()
    monkeypatch.chdir(tmp_path)
    rc = diagnose_kernel_push.main(["--notebook-dir", "kernels/eval"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "falling back to kernels/sft/kernel-metadata.json" in out
    assert "kernel id: monibeefudgekins/akarui-sft-training" in out
    assert _FakeApi.pushed_dirs == ["kernels/sft"]


def test_eval_meta_present_uses_eval_no_fallback(tmp_path: Path, monkeypatch, capsys):
    _write_meta(tmp_path / "kernels" / "eval" / "kernel-metadata.json",
                "monibeefudgekins/akarui-eval")
    _write_meta(tmp_path / "kernels" / "sft" / "kernel-metadata.json",
                "monibeefudgekins/akarui-sft-training")
    _install_fake_kaggle(monkeypatch)
    _FakeApi.pushed_dirs.clear()
    monkeypatch.chdir(tmp_path)
    rc = diagnose_kernel_push.main(["--notebook-dir", "kernels/eval"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "falling back" not in out
    assert "kernel id: monibeefudgekins/akarui-eval" in out
    assert _FakeApi.pushed_dirs == ["kernels/eval"]


def test_both_missing_still_fails_closed(tmp_path: Path, monkeypatch, capsys):
    _install_fake_kaggle(monkeypatch)
    monkeypatch.chdir(tmp_path)
    rc = diagnose_kernel_push.main(["--notebook-dir", "kernels/eval"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "not found" in captured.err
