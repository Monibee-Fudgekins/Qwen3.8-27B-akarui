"""Regression tests for the 2026-12-29 baseline extraction failures.

Run #34 recorded a baseline from 2/12 tasks. The base model is a
thinking model and generation left thinking enabled, so 7 outputs
were pure reasoning prose truncated at the 4096-token budget
(generated.py began "We need answer user wants only Python code in
fenced block. Need solve ..."), adult-census-income extracted a
204-byte fragment quoted inside the reasoning (NameError:
check_array), and heart-disease/abalone/wine-quality extracted
partial functions that never wrote predictions.csv.

Fixes covered here: think-block stripping, best-block extraction
with compile validation, prose rejection, and one automatic repair
retry in the solver. No network/GPU; generation is mocked and
execution uses the real sandboxed Executor on tiny programs.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.evaluation.solver import CompetitionSolver, extract_code

HEART_ROWS = [
    ["id", "target", "sex", "age", "chol"],
    ["1", "0", "0", "63", "233"],
    ["2", "1", "1", "37", "250"],
    ["3", "1", "1", "41", "204"],
    ["4", "1", "1", "56", "236"],
    ["5", "1", "1", "57", "354"],
    ["6", "1", "1", "57", "192"],
    ["7", "0", "0", "56", "294"],
    ["8", "0", "0", "44", "263"],
    ["9", "0", "0", "52", "199"],
    ["10", "0", "0", "57", "131"],
]

SOLUTION = (
    "```python\n"
    "import csv\n"
    "with open('val.csv', newline='') as f:\n"
    "    rows = list(csv.DictReader(f))\n"
    "with open('predictions.csv', 'w', newline='') as f:\n"
    "    w = csv.writer(f)\n"
    "    w.writerow(['id', 'prediction'])\n"
    "    for r in rows:\n"
    "        w.writerow([r['id'], int(r['sex'])])\n"
    "```\n"
)

# Shape of the 7 prose failures: reasoning that never reaches code.
PROSE = (
    "We need answer user wants only Python code in fenced block. "
    "Need solve telco-churn tabular classification roc_auc. Need "
    "produce complete runnable Python solution using stdlib pandas "
    "numpy sklearn. Need think robust. We have train_local 5662, "
    "val 1381. Need predict probabilities. Could use gradient "
    "boosting or RandomForest. But must fit only on train_local; "
    "CV on train is allowed. However over-tuning may not "
    "generalize? Held-out from same distribution, okay.\n"
)


def _downloader(competition_id: str, dest_dir: Path) -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with (dest_dir / "train.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(HEART_ROWS)
    return dest_dir


def _solver(tmp_path: Path, generate) -> CompetitionSolver:
    return CompetitionSolver(
        generate,
        data_root=tmp_path / "data",
        execution_timeout_s=60,
        downloader=_downloader,
    )


# --- extraction -----------------------------------------------------


def test_extract_rejects_reasoning_prose():
    with pytest.raises(ValueError, match="no compilable"):
        extract_code(PROSE)


def test_extract_strips_think_block():
    text = "<think>\n" + PROSE + "</think>\n" + SOLUTION
    assert "predictions.csv" in extract_code(text)


def test_extract_unclosed_think_is_not_code():
    with pytest.raises(ValueError):
        extract_code("<think>\n" + PROSE)


def test_extract_prefers_solution_over_quoted_fragment():
    # adult-census-income shape: a fragment fence inside reasoning,
    # then the real solution. First-fence extraction took the
    # fragment; best-block extraction must take the solution.
    fragment = (
        "```python\n"
        "X = check_array(X, accept_sparse=False)\n"
        "if self.categorical_features is not None:\n"
        "    X = np.asarray(X, dtype=np.float64)\n"
        "    ...\n"
        "```\n"
    )
    code = extract_code(PROSE + fragment + SOLUTION)
    assert "predictions.csv" in code
    assert "check_array" not in code


def test_extract_unclosed_final_fence():
    text = PROSE + SOLUTION.rstrip().removesuffix("```")
    assert "predictions.csv" in extract_code(text)


def test_extract_salvages_unfenced_code_after_prose():
    text = PROSE + SOLUTION.removeprefix("```python\n").removesuffix("```\n")
    assert "predictions.csv" in extract_code(text)


def test_extract_noncompiling_fence_raises():
    with pytest.raises(ValueError, match="does not compile"):
        extract_code("```python\ndef add_features(df):\n    X = df.copy(\n```\n")


# --- repair retry ---------------------------------------------------


def test_solver_repairs_prose_then_scores(tmp_path):
    prompts = []

    def generate(prompt: str) -> str:
        prompts.append(prompt)
        return PROSE if len(prompts) == 1 else SOLUTION

    result = _solver(tmp_path, generate)({"competition_id": "heart-disease"})
    assert result["status"] == "run"
    assert result["score"] == pytest.approx(1.0)
    assert len(prompts) == 2
    assert "previous attempt failed" in prompts[1]


def test_solver_repairs_crash_then_scores(tmp_path):
    # check_array shape: compilable code, NameError at runtime.
    crash = "```python\nX = check_array(X)\n```\n"
    outputs = iter([crash, SOLUTION])
    result = _solver(tmp_path, lambda prompt: next(outputs))(
        {"competition_id": "heart-disease"}
    )
    assert result["status"] == "run"
    assert result["score"] == pytest.approx(1.0)


def test_solver_repairs_missing_predictions_then_scores(tmp_path):
    # heart-disease/abalone shape: runs clean, writes nothing.
    fragment = "```python\ndef make_models():\n    return []\n```\n"
    outputs = iter([fragment, SOLUTION])
    result = _solver(tmp_path, lambda prompt: next(outputs))(
        {"competition_id": "heart-disease"}
    )
    assert result["status"] == "run"
    assert result["score"] == pytest.approx(1.0)


def test_solver_gives_up_after_one_retry(tmp_path):
    calls = []

    def generate(prompt: str) -> str:
        calls.append(prompt)
        return PROSE

    result = _solver(tmp_path, generate)({"competition_id": "heart-disease"})
    assert result["status"] == "error"
    assert result["score"] is None
    assert "after one repair retry" in result["error"]
    assert len(calls) == 2
