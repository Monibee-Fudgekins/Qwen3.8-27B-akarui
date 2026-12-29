"""Regression tests for the 2026-12-28 baseline-eval failures.

Kernel monibeefudgekins/akarui-eval-baseline scored 0/12:
1. 10 tasks exited 2: the Executor was handed a RELATIVE sandbox
   dir (``evaluation-data/<task>/work``, from the relative
   ``data_root`` in configs/evaluation.yaml) and passed
   ``<relative>/generated.py`` as the script while also setting
   ``cwd=<relative>``, so the interpreter looked for the doubled
   path. Existing tests all used absolute ``tmp_path`` dirs.
2. sms-spam split died on a UTF-8 decode error: ``spam.csv`` is
   latin-1, the split opened it as strict UTF-8.
3. mnist generation CUDA-OOMed: 785 schema lines made a
   multi-thousand-token prompt and generation inherited
   ``use_cache=False`` from the training loader, so decode
   materialized full-sequence logits over a 248320 vocab.
"""

from __future__ import annotations

import csv
import sys
import types
from contextlib import contextmanager
from pathlib import Path

from src.agent.executor import Executor
from src.evaluation.solver import CompetitionSolver, ModelGenerator, build_prompt


def test_executor_relative_sandbox_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executor = Executor(
        sandbox_dir="evaluation-data/adult-census-income/work",
        default_timeout_s=60,
    )
    result = executor.run_code(
        "open('predictions.csv', 'w').write('id,prediction\\n0,1\\n')\n"
        "print('ran')\n"
    )
    assert result.succeeded, result.stderr
    assert "ran" in result.stdout
    written = (
        tmp_path
        / "evaluation-data/adult-census-income/work/predictions.csv"
    )
    assert written.is_file()


def _downloader_writing(payload: bytes):
    def _download(competition_id: str, dest_dir: Path) -> Path:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "train.csv").write_bytes(payload)
        return dest

    return _download


def test_solver_relative_data_root_end_to_end(tmp_path: Path, monkeypatch):
    """The exact production shape: relative data_root, real Executor."""
    monkeypatch.chdir(tmp_path)
    rows = [["age", "HeartDisease"]] + [
        [str(40 + i), str(i % 2)] for i in range(20)
    ]
    payload = ("\n".join(",".join(r) for r in rows) + "\n").encode()
    solution = (
        "import csv\n"
        "rows = list(csv.DictReader(open('val.csv', newline='')))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'prediction'])\n"
        "    for i, _ in enumerate(rows): w.writerow([i, 0])\n"
    )
    solver = CompetitionSolver(
        lambda prompt: f"```python\n{solution}```",
        data_root="evaluation-data",
        execution_timeout_s=60,
        downloader=_downloader_writing(payload),
    )
    result = solver({"competition_id": "heart-failure", "metric": "Accuracy"})
    assert result["status"] == "run", result
    assert result["score"] is not None


def test_sms_spam_latin1_csv_splits_and_scores(tmp_path: Path):
    lines = ["v1,v2"]
    for i in range(40):
        if i % 2:
            lines.append(f"spam,WIN \xa31000 cash prize {i} call now")
        else:
            lines.append(f"ham,see you at caf\xe9 {i} later")
    payload = ("\n".join(lines) + "\n").encode("latin-1")
    solution = (
        "import csv\n"
        "rows = list(csv.DictReader(open('val.csv', newline='', "
        "encoding='utf-8')))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'prediction'])\n"
        "    for i, r in enumerate(rows):\n"
        "        w.writerow([i, 1 if 'WIN' in r['v2'] else 0])\n"
    )
    solver = CompetitionSolver(
        lambda prompt: f"```python\n{solution}```",
        data_root=tmp_path / "data",
        execution_timeout_s=60,
        downloader=_downloader_writing(payload),
    )
    result = solver({"competition_id": "sms-spam", "metric": "F1"})
    assert result["status"] == "run", result
    assert result["score"] == 1.0
    # Split output is normalized to UTF-8, characters preserved.
    train_local = tmp_path / "data/sms-spam/work/train_local.csv"
    assert "\xa3" in train_local.read_text(encoding="utf-8")


def test_detect_csv_encoding(tmp_path: Path):
    from src.evaluation.solver import _detect_csv_encoding

    latin1 = tmp_path / "spam.csv"
    latin1.write_bytes("v1,v2\nspam,win \xa31000\n".encode("latin-1"))
    assert _detect_csv_encoding(latin1) == "latin-1"

    utf8 = tmp_path / "ok.csv"
    utf8.write_text("a,b\ncaf\xe9,1\n", encoding="utf-8")
    assert _detect_csv_encoding(utf8) == "utf-8-sig"

    # Invalid byte only after a large valid prefix: a prefix
    # sample would miss it and fail mid-split.
    late = tmp_path / "late.csv"
    late.write_bytes(b"a,b\n" + b"x,1\n" * 400_000 + b"spam,\xa3\n")
    assert _detect_csv_encoding(late) == "latin-1"


def test_wide_schema_prompt_is_summarized():
    columns = ["label"] + [f"pixel{i}" for i in range(784)]
    prompt = build_prompt(
        "mnist",
        {"metric": "accuracy", "task_type": "image_classification"},
        target_column="label",
        id_column=None,
        columns=columns,
        column_types={name: "int" for name in columns},
        n_train_rows=48000,
        n_val_rows=12000,
        sample_rows="1,0,0,0\n",
        files=["train_local.csv", "val.csv"],
    )
    assert "745 more columns omitted" in prompt
    assert "- label: int" in prompt
    assert "- pixel783: int" in prompt
    assert "pixel400" not in prompt
    # Old prompt was ~13k chars of schema alone.
    assert len(prompt) < 7000


def test_narrow_schema_prompt_unchanged():
    columns = ["age", "sex", "target"]
    prompt = build_prompt(
        "heart-failure",
        {"metric": "accuracy"},
        target_column="target",
        id_column=None,
        columns=columns,
        column_types={name: "int" for name in columns},
        n_train_rows=10,
        n_val_rows=2,
        sample_rows="1,0,1\n",
        files=["train_local.csv", "val.csv"],
    )
    for name in columns:
        assert f"- {name}: int" in prompt
    assert "omitted" not in prompt


def test_model_generator_enables_kv_cache(monkeypatch):
    """Generation must pass use_cache=True (training loader sets False)."""
    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda seed: None
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed_all=lambda seed: None,
        empty_cache=lambda: None,
    )

    @contextmanager
    def _no_grad():
        yield

    fake_torch.no_grad = _no_grad
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    seen = {}

    class FakeTensor:
        shape = (1, 2)

        def to(self, device):
            return self

    class FakeModel:
        def parameters(self):
            return iter([types.SimpleNamespace(device="cpu")])

        def generate(self, **kwargs):
            seen.update(kwargs)
            return [[10, 20, 30, 40]]

    class FakeTokenizer:
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": FakeTensor()}

        def decode(self, tokens, skip_special_tokens=True):
            return f"tokens={list(tokens)}"

    generate = ModelGenerator(FakeModel(), FakeTokenizer(), max_new_tokens=8)
    assert generate("prompt") == "tokens=[30, 40]"
    assert seen.get("use_cache") is True
    assert seen.get("do_sample") is False
    assert seen.get("max_new_tokens") == 8
