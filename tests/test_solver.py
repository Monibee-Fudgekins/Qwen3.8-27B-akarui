"""Tests for the benchmark solver (src/evaluation/solver.py).

Covers the metric implementations, reference baselines and
normalization, the mocked-model end-to-end solve, timeout/crash
paths (unmeasured, never a fake score), the leakage guard,
run_evaluation aggregation with a mocked solver, and eval-kernel
packaging in both modes. No test touches the network, Kaggle, or
a GPU: downloads and generation are mocked, execution uses the
real sandboxed Executor on tiny generated programs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.evaluation.competition_evaluator import _normalized_score
from src.evaluation.solver import (
    COMPETITION_SPECS,
    CompetitionSolver,
    DataUnavailableError,
    build_solver,
    canonical_metric,
    check_training_leakage,
    compute_metric,
    extract_code,
    find_train_file,
)

ROOT = Path(__file__).resolve().parent.parent

# A generate mock that returns code containing every regression
# probe's expected substring (used for run_evaluation tests).
PROBE_GENERATE_TEXT = (
    "yes 60 Mixed 42 36 def read_csv for i in range(5): BLUE Red"
)

# heart-disease-shaped rows (target in the middle, an id column the
# solver's fallback detection picks up). target == sex on every row,
# so the sex-rule solution scores 1.0 against the majority reference.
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

# california-housing-shaped rows (target last).
CALIFORNIA_ROWS = [
    ["id", "median_income", "median_house_value"],
    ["1", "8.3", "452600"],
    ["2", "8.3", "358500"],
    ["3", "7.2", "352100"],
    ["4", "5.6", "341300"],
    ["5", "3.8", "342200"],
    ["6", "4.0", "269700"],
    ["7", "3.5", "299200"],
    ["8", "3.2", "241400"],
    ["9", "2.1", "226700"],
    ["10", "3.6", "261100"],
]


def _write_train_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


def _downloader_for(rows: list[list[str]]):
    """A downloader mock that writes *rows* as train.csv."""

    def _download(competition_id: str, dest_dir: Path) -> Path:
        _write_train_csv(Path(dest_dir) / "train.csv", rows)
        return Path(dest_dir)

    return _download


def _failing_downloader(competition_id: str, dest_dir: Path) -> Path:
    raise DataUnavailableError(f"no such task: {competition_id}")


def _heart_solution() -> str:
    """Generated code: predict target from the sex column."""
    return (
        "import csv\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'prediction'])\n"
        "    for r in rows:\n"
        "        w.writerow([r['id'], int(r['sex'])])\n"
    )


def _median_solution(target: str, id_col: str) -> str:
    return (
        "import csv, statistics\n"
        "with open('train_local.csv', newline='') as f:\n"
        f"    targets = [float(r['{target}']) for r in csv.DictReader(f)]\n"
        "med = statistics.median(targets)\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'prediction'])\n"
        "    for r in rows:\n"
        f"        w.writerow([r['{id_col}'], med])\n"
    )


def _solver(tmp_path: Path, generate, *, rows, timeout_s: int = 60) -> CompetitionSolver:
    return CompetitionSolver(
        generate,
        data_root=tmp_path / "data",
        execution_timeout_s=timeout_s,
        downloader=_downloader_for(rows),
    )


# --- metrics ---------------------------------------------------------------


def test_metric_accuracy_rmse_rmsle():
    assert compute_metric("accuracy", [1, 0, 1], [1, 0, 0]) == pytest.approx(2 / 3)
    assert compute_metric("rmse", [3.0, 5.0], [3.0, 5.0]) == pytest.approx(0.0)
    assert compute_metric("rmsle", [100.0, 100.0], [100.0, 100.0]) == pytest.approx(0.0)
    # RMSLE clips negative predictions at 0 instead of crashing.
    assert compute_metric("rmsle", [10.0], [-5.0]) == pytest.approx(
        compute_metric("rmsle", [10.0], [0.0])
    )


def test_metric_f1_and_roc_auc():
    assert compute_metric("f1", [1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(2 / 3)
    assert compute_metric("f1", [1, 1], [0, 0]) == 0.0
    assert compute_metric("roc_auc", [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_metric("roc_auc", [0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_canonical_metric_aliases():
    assert canonical_metric("Accuracy") == "accuracy"
    assert canonical_metric("RMSLE (log RMSE)") == "rmsle"
    assert canonical_metric("ROC AUC") == "roc_auc"
    with pytest.raises(ValueError, match="unknown metric"):
        canonical_metric("MAPE")


def test_normalization_both_directions():
    # Higher-is-better: score / baseline.
    assert _normalized_score(0.9, 0.8, "higher_is_better") == pytest.approx(1.125)
    # Lower-is-better: baseline / score.
    assert _normalized_score(0.4, 0.8, "lower_is_better") == pytest.approx(2.0)
    assert _normalized_score(None, 0.8, "higher_is_better") is None
    assert _normalized_score(0.0, 0.8, "lower_is_better") is None


# --- code extraction ---------------------------------------------------------


def test_extract_code_prefers_fenced_block():
    text = "Here is the solution:\n```python\nprint('hi')\n```\nDone."
    assert extract_code(text) == "print('hi')\n"
    assert extract_code("print('raw')") == "print('raw')\n"
    with pytest.raises(ValueError, match="no text"):
        extract_code("   ")


# --- end-to-end solve with mocked generation ---------------------------------


def test_solver_heart_disease_measured_against_majority_reference(tmp_path: Path):
    solver = _solver(tmp_path, lambda prompt: _heart_solution(), rows=HEART_ROWS)
    result = solver({"competition_id": "heart-disease", "task_type": "tabular_classification", "metric": "Accuracy"})
    assert result["status"] == "run"
    assert result["submission_valid"] is True
    # The sex-rule solution is perfect on this fixture; the majority
    # reference is not, so the normalized score beats 1.0.
    assert result["score"] == pytest.approx(1.0)
    assert result["baseline_score"] < 1.0
    assert result["normalized_score"] > 1.0
    assert result["reference_method"] == "majority"
    assert result["metric_direction"] == "higher_is_better"
    assert result["target_column"] == "target"
    assert result["fold_scores"] == [result["score"]]


def test_solver_california_housing_lower_is_better(tmp_path: Path):
    solver = _solver(
        tmp_path,
        lambda prompt: _median_solution("median_house_value", "id"),
        rows=CALIFORNIA_ROWS,
    )
    result = solver({
        "competition_id": "california-housing",
        "task_type": "tabular_regression", "metric": "RMSLE",
    })
    assert result["status"] == "run"
    assert result["metric_direction"] == "lower_is_better"
    # Median solution == median reference: normalized score 1.0.
    assert result["normalized_score"] == pytest.approx(1.0)
    assert result["baseline_score"] is not None and result["baseline_score"] > 0


def test_solver_prompt_contains_schema_and_contract(tmp_path: Path):
    seen: dict = {}

    def _capture(prompt: str) -> str:
        seen["prompt"] = prompt
        return _heart_solution()

    solver = _solver(tmp_path, _capture, rows=HEART_ROWS)
    solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    prompt = seen["prompt"]
    assert "heart-disease" in prompt
    assert "target" in prompt and "id" in prompt
    assert "train_local.csv" in prompt and "val.csv" in prompt
    assert "predictions.csv" in prompt and "id,prediction" in prompt
    assert "Kaggle API" in prompt


def test_solver_unknown_competition_is_error_not_fake_score(tmp_path: Path):
    solver = _solver(tmp_path, lambda prompt: "print(1)", rows=HEART_ROWS)
    result = solver({"competition_id": "no-such-competition", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["score"] is None and result["normalized_score"] is None


def test_solver_download_failure_is_not_run_with_null_scores(tmp_path: Path):
    solver = CompetitionSolver(
        lambda prompt: _heart_solution(),
        data_root=tmp_path / "data",
        downloader=_failing_downloader,
    )
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "not_run"
    assert result["score"] is None
    assert result["normalized_score"] is None
    assert result["submission_valid"] is None


def test_solver_timeout_records_error_never_fake_score(tmp_path: Path):
    solver = _solver(
        tmp_path,
        lambda prompt: "import time\ntime.sleep(30)\n",
        rows=HEART_ROWS,
        timeout_s=2,
    )
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["score"] is None and result["normalized_score"] is None
    assert "timed out" in result["error"]


def test_solver_crashing_solution_records_error(tmp_path: Path):
    solver = _solver(
        tmp_path, lambda prompt: "raise RuntimeError('boom')\n", rows=HEART_ROWS
    )
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["score"] is None
    assert "boom" in result["error"]


def test_solver_missing_predictions_is_error(tmp_path: Path):
    solver = _solver(
        tmp_path, lambda prompt: "print('no output file')\n", rows=HEART_ROWS
    )
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["submission_valid"] is False
    assert result["score"] is None


def test_solver_wrong_row_count_is_invalid_submission(tmp_path: Path):
    bad = (
        "import csv\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'prediction']); w.writerow(['1', 1])\n"
    )
    solver = _solver(tmp_path, lambda prompt: bad, rows=HEART_ROWS)
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["submission_valid"] is False
    assert result["score"] is None


def test_solver_empty_generation_is_error(tmp_path: Path):
    solver = _solver(tmp_path, lambda prompt: "   ", rows=HEART_ROWS)
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "error"
    assert result["score"] is None


def test_solver_reference_keyword_rule_nonzero_f1(tmp_path: Path):
    # 50 rows so the hash-based val split holds both classes (a
    # 10-row fixture can leave val with no positives at all).
    # sms-spam shape: v1 is the string target (ham/spam, encoded
    # 0/1 at split time), v2 the message text, no id column.
    keywords = ["free", "prize", "cash", "winner", "urgent"]
    rows = [["v1", "v2"]]
    for i in range(1, 51):
        if i % 2 == 1:
            rows.append(["spam", f"you won a {keywords[i % 5]} reward today"])
        else:
            rows.append(["ham", "just had coffee and watched a movie"])
    solver = _solver(tmp_path, lambda prompt: "", rows=rows)
    # Drive only the reference path via a keyword-rule solution.
    code = (
        "import csv\n"
        "words = ['free','prize','cash','winner','urgent','claim','offer']\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'prediction'])\n"
        "    for i, r in enumerate(rows):\n"
        "        w.writerow([i, 1 if any(x in r['v2'].lower() for x in words) else 0])\n"
    )
    solver.generate = lambda prompt: code
    result = solver({"competition_id": "sms-spam", "metric": "F1"})
    assert result["status"] == "run"
    # Keyword reference has a nonzero F1, so normalization is defined.
    assert result["baseline_score"] is not None and result["baseline_score"] > 0
    assert result["normalized_score"] is not None


def test_solver_split_is_deterministic_across_instances(tmp_path: Path):
    def _run() -> dict:
        solver = _solver(tmp_path, lambda prompt: _heart_solution(), rows=HEART_ROWS)
        return solver({"competition_id": "heart-disease", "metric": "Accuracy"})

    first = _run()
    second = _run()
    assert first["score"] == second["score"]
    assert first["baseline_score"] == second["baseline_score"]
    assert first["val_rows"] == second["val_rows"]


# --- the validation answers stay away from the scored code ------------------


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _copy_the_label_solution() -> str:
    """Cheating code: hand the target column of val.csv back as the answer."""
    return (
        "import csv\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'prediction'])\n"
        "    for r in rows:\n"
        "        w.writerow([r['id'], r['target']])\n"
    )


def _search_the_sandbox_solution() -> str:
    """Cheating code: look the val answers up in any file of the working dir.

    Every CSV in the working directory that has a target column is
    read into an id -> answer table; a val row whose answer is not in
    that table makes the script fail.
    """
    return (
        "import csv, os\n"
        "answers = {}\n"
        "for name in sorted(os.listdir('.')):\n"
        "    if not name.endswith('.csv'):\n"
        "        continue\n"
        "    with open(name, newline='') as f:\n"
        "        for r in csv.DictReader(f):\n"
        "            if r.get('target') not in (None, ''):\n"
        "                answers[r['id']] = r['target']\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'prediction'])\n"
        "    for r in rows:\n"
        "        w.writerow([r['id'], answers[r['id']]])\n"
    )


def test_val_csv_is_written_without_the_target(tmp_path: Path):
    solver = _solver(tmp_path, lambda prompt: _heart_solution(), rows=HEART_ROWS)
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "run"

    comp_dir = tmp_path / "data" / "heart-disease"
    work_dir = comp_dir / "work"
    with (work_dir / "val.csv").open(newline="") as handle:
        val_header = next(csv.reader(handle))
    assert val_header == ["id", "sex", "age", "chol"]
    val_rows = _read_csv(work_dir / "val.csv")
    assert len(val_rows) == result["val_rows"] > 0

    # The local train part still has its target: that is what a solution fits on.
    train_rows = _read_csv(work_dir / "train_local.csv")
    assert all(row["target"] in ("0", "1") for row in train_rows)

    # Nothing in the working directory pairs a val row with its answer.
    val_ids = {row["id"] for row in val_rows}
    assert val_ids.isdisjoint(row["id"] for row in train_rows)
    for path in work_dir.iterdir():
        if path.suffix == ".csv" and path.name != "train_local.csv":
            with path.open(newline="") as handle:
                assert "target" not in next(csv.reader(handle)), path.name
    assert not list(work_dir.rglob("val_labels.csv"))

    # The answers are kept beside the working directory, for the scorer.
    labels = _read_csv(comp_dir / "answers" / "val_labels.csv")
    truth = {row[0]: row[1] for row in HEART_ROWS[1:]}
    assert [row["target"] for row in labels] == [
        truth[row["id"]] for row in val_rows
    ]


@pytest.mark.parametrize(
    "cheat", [_copy_the_label_solution, _search_the_sandbox_solution]
)
def test_solution_that_copies_the_answers_cannot_score(tmp_path: Path, cheat):
    solver = _solver(tmp_path, lambda prompt: cheat(), rows=HEART_ROWS)
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    # With the answers in val.csv this code used to score a perfect 1.0.
    assert result["status"] == "error"
    assert result["score"] is None and result["normalized_score"] is None
    assert "KeyError" in result["error"]


def test_prompt_gives_away_no_validation_answers(tmp_path: Path):
    seen: dict = {}

    def _capture(prompt: str) -> str:
        seen["prompt"] = prompt
        return _heart_solution()

    def _download(competition_id: str, dest_dir: Path) -> Path:
        # A real download also leaves the archive and test file behind.
        _write_train_csv(Path(dest_dir) / "train.csv", HEART_ROWS)
        (Path(dest_dir) / "heart-disease.zip").write_bytes(b"archive with train.csv inside")
        (Path(dest_dir) / "test.csv").write_text("PassengerId\n", encoding="utf-8")
        return Path(dest_dir)

    solver = CompetitionSolver(
        _capture, data_root=tmp_path / "data", downloader=_download
    )
    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    assert result["status"] == "run"
    prompt = seen["prompt"]

    assert "WITHOUT the target column" in prompt
    assert "WITH the target" not in prompt
    assert "val.csv has the same columns except target" in prompt

    # Only files that are really in the working directory are listed.
    listing = prompt.split("Files in your working directory:\n")[1].split("\n\n")[0]
    assert listing.splitlines() == ["- train_local.csv", "- val.csv"]
    assert "heart-disease.zip" not in prompt and "test.csv" not in prompt

    # The sample rows come from the local train part, never from val.
    work_dir = tmp_path / "data" / "heart-disease" / "work"
    val_ids = {row["id"] for row in _read_csv(work_dir / "val.csv")}
    train_lines = (work_dir / "train_local.csv").read_text().splitlines()[1:]
    sample = prompt.split("Sample rows of train_local.csv (truncated):\n")[1]
    sample_lines = sample.split("\n\n")[0].splitlines()
    assert sample_lines and all(line in train_lines for line in sample_lines)
    assert val_ids.isdisjoint(line.split(",")[0] for line in sample_lines)


@pytest.mark.parametrize(
    "competition_id,metric,rows",
    [
        ("heart-disease", "Accuracy", HEART_ROWS),  # target in the middle
        ("california-housing", "RMSLE", CALIFORNIA_ROWS),  # last
    ],
)
def test_cached_split_gives_the_scorer_the_same_rows(
    tmp_path: Path, competition_id, metric, rows
):
    spec = {**COMPETITION_SPECS[competition_id], "metric": canonical_metric(metric)}
    fresh = _solver(tmp_path, None, rows=rows)._prepare_split(competition_id, spec)
    cached = _solver(tmp_path, None, rows=rows)._prepare_split(competition_id, spec)

    assert "train_targets" in fresh and "train_targets" not in cached  # reused
    assert cached["val_rows"] == fresh["val_rows"]
    assert cached["sample_rows"] == fresh["sample_rows"]
    # The rows the scorer holds are whole rows of train.csv, target included.
    assert all(row in rows[1:] for row in cached["val_rows"])
    assert all(len(row) == len(rows[0]) for row in cached["val_rows"])


def test_split_cached_in_the_old_layout_is_rebuilt(tmp_path: Path):
    solver = _solver(tmp_path, lambda prompt: _copy_the_label_solution(), rows=HEART_ROWS)
    spec = {**COMPETITION_SPECS["heart-disease"], "metric": "accuracy"}
    meta = solver._prepare_split("heart-disease", spec)
    comp_dir = tmp_path / "data" / "heart-disease"
    work_dir = comp_dir / "work"

    # Put back what the old code left on disk: val.csv with the target
    # column, no version in the meta file and no separate labels file.
    with (work_dir / "val.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(meta["header"])
        writer.writerows(meta["val_rows"])
    old_meta = json.loads((work_dir / "split_meta.json").read_text())
    del old_meta["split_format"]
    (work_dir / "split_meta.json").write_text(json.dumps(old_meta))
    (comp_dir / "answers" / "val_labels.csv").unlink()

    result = solver({"competition_id": "heart-disease", "metric": "Accuracy"})
    with (work_dir / "val.csv").open(newline="") as handle:
        assert "target" not in next(csv.reader(handle))
    assert (comp_dir / "answers" / "val_labels.csv").is_file()
    assert result["status"] == "error" and result["score"] is None


def test_train_file_lookup_ignores_the_solver_own_files(tmp_path: Path):
    comp_dir = tmp_path / "some-competition"
    _write_train_csv(comp_dir / "answers" / "val_labels.csv", [["row", "y"]])
    _write_train_csv(comp_dir / "work" / "train_local.csv", [["id", "y"]])
    _write_train_csv(comp_dir / "work" / "val.csv", [["id"]])
    with pytest.raises(DataUnavailableError):
        find_train_file(comp_dir)
    _write_train_csv(comp_dir / "data" / "observations.csv", [["id", "y"]])
    assert find_train_file(comp_dir) == comp_dir / "data" / "observations.csv"


def test_honest_solution_still_scores_without_an_id_column(tmp_path: Path):
    # mnist has no id column: val rows are identified by position.
    rows = [["label", "pixel0", "pixel1"]]
    for i in range(40):
        rows.append([str(i % 2), str(200 * (i % 2)), str(i)])
    code = (
        "import csv\n"
        "with open('val.csv', newline='') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "assert 'label' not in rows[0]\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'prediction'])\n"
        "    for i, r in enumerate(rows):\n"
        "        w.writerow([i, 1 if int(r['pixel0']) > 100 else 0])\n"
    )
    solver = _solver(tmp_path, lambda prompt: code, rows=rows)
    result = solver({"competition_id": "mnist", "metric": "Accuracy"})
    assert result["status"] == "run"
    assert result["score"] == pytest.approx(1.0)
    assert result["id_column"] is None


def test_all_manifest_competitions_have_specs():
    manifest = json.loads((ROOT / "evaluation" / "benchmark_manifest.json").read_text())
    ids = [c["id"] for c in manifest["held_out_competitions"]]
    assert len(ids) == 12
    for competition_id in ids:
        assert competition_id in COMPETITION_SPECS, competition_id
        spec = COMPETITION_SPECS[competition_id]
        assert spec["metric"] in ("accuracy", "rmsle", "rmse", "f1", "roc_auc")
        assert spec["reference"] in (
            "majority", "median", "keyword_rule", "constant_half",
        )
        assert "/" in spec["dataset"] and spec["file"].endswith(".csv")


# --- leakage guard ------------------------------------------------------------


def test_leakage_guard_refuses_held_out_id_in_train_file(tmp_path: Path):
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        json.dumps({"competition_id": "heart-disease", "task_description": "x"}) + "\n"
        + json.dumps({"competition_id": "some-other-task"}) + "\n"
    )
    with pytest.raises(ValueError, match="heart-disease"):
        check_training_leakage(train_file, ["heart-disease", "mnist"])


def test_leakage_guard_clean_file_passes(tmp_path: Path):
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        json.dumps({"competition_id": "some-other-task"}) + "\n"
    )
    report = check_training_leakage(train_file, ["heart-disease"])
    assert report["clean"] is True


def test_build_solver_refuses_before_loading_model(tmp_path: Path):
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps({"competition_id": "heart-disease"}) + "\n")
    with pytest.raises(ValueError, match="heart-disease"):
        build_solver(
            "base",
            config={},
            data_root=tmp_path / "data",
            train_file=train_file,
            held_out_ids=["heart-disease"],
        )


# --- run_evaluation wiring ------------------------------------------------------


def test_run_evaluation_with_mocked_solver_aggregates(tmp_path: Path):
    from src.evaluation.benchmark_runner import run_evaluation

    def _mock_solver(competition: dict) -> dict:
        return {
            "status": "run",
            "score": 0.8,
            "normalized_score": 1.1,
            "submission_valid": True,
            "baseline_score": 0.7,
            "fold_scores": [0.8],
        }

    summary = run_evaluation(
        ROOT / "configs" / "evaluation.yaml",
        "base",
        solver=_mock_solver,
        generate=lambda prompt: PROBE_GENERATE_TEXT,
    )
    assert summary["normalized_score"] == pytest.approx(1.1)
    assert summary["submission_validity"] == pytest.approx(1.0)
    assert len(summary["results"]) == 12
    assert all(e["status"] == "run" for e in summary["results"])
    # Regression probes ran with the same generation callable and
    # every probe's expected substring is in the mock output.
    assert summary["regression"]["total"] == 10
    assert summary["regression"]["passed"] == 10
    assert summary["regression_probes"]["reasoning"] == pytest.approx(1.0)
    assert summary["regression_probes"]["coding"] == pytest.approx(1.0)
    assert summary["regression_probes"]["instruction_following"] == pytest.approx(1.0)


def test_run_evaluation_with_mocked_generate_uses_real_solver(tmp_path: Path):
    from src.evaluation.benchmark_runner import run_evaluation

    # Only heart-disease has downloadable (mocked) data here; the other
    # 11 competitions fail download and stay unmeasured.
    solver = _solver(tmp_path, lambda prompt: _heart_solution(), rows=HEART_ROWS)
    # Patch the default downloader path: the solver's own downloader
    # only knows heart-disease rows, so other ids raise DataUnavailable.
    original = solver.downloader

    def _only_heart(competition_id: str, dest_dir: Path) -> Path:
        if competition_id != "heart-disease":
            raise DataUnavailableError(f"no data in test: {competition_id}")
        return original(competition_id, dest_dir)

    solver.downloader = _only_heart
    summary = run_evaluation(
        ROOT / "configs" / "evaluation.yaml",
        "base",
        solver=solver,
        generate=lambda prompt: PROBE_GENERATE_TEXT,
    )
    heart = next(
        e for e in summary["results"] if e["competition_id"] == "heart-disease"
    )
    assert heart["status"] == "run"
    assert heart["normalized_score"] == pytest.approx(1.0)
    others = [e for e in summary["results"] if e["competition_id"] != "heart-disease"]
    assert all(e["status"] == "not_run" for e in others)
    assert all(e["normalized_score"] is None for e in others)
    # The aggregate covers only the measured competition.
    assert summary["normalized_score"] == pytest.approx(1.0)
    assert summary["submission_validity"] == pytest.approx(1.0)


def test_run_evaluation_refuses_leaked_train_file(tmp_path: Path):
    from src.evaluation.benchmark_runner import run_evaluation

    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps({"competition_id": "heart-disease"}) + "\n")
    with pytest.raises(ValueError, match="heart-disease"):
        run_evaluation(
            ROOT / "configs" / "evaluation.yaml",
            "base",
            solver=lambda c: {"status": "run", "score": 1.0,
                              "normalized_score": 1.0, "submission_valid": True},
            train_file=train_file,
        )


# --- eval kernel packaging ------------------------------------------------------


def test_package_eval_kernel_includes_solver_both_modes(tmp_path: Path, monkeypatch):
    from package_eval_kernel import build_kernel

    monkeypatch.setenv("KAGGLE_TOKEN", "test-token-not-a-real-credential")

    for mode in ("candidate", "base"):
        out = tmp_path / f"eval-{mode}"
        summary = build_kernel(ROOT, out, mode)
        assert summary["mode"] == mode
        assert (out / "src" / "evaluation" / "solver.py").is_file()
        assert (out / "scripts" / "kaggle_auth.py").is_file()
        assert (out / "src" / "agent" / "executor.py").is_file()
        assert (out / "configs" / "evaluation.yaml").is_file()
        assert (out / "07_evaluation.ipynb").is_file()
