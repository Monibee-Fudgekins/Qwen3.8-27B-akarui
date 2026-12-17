"""Tests for the weekly training rows job.

Three layers:

* the synthetic tasks and the merge step are standard library only and
  always run;
* the solution templates are checked statically everywhere (they parse,
  they import only what is allowed);
* the tests that RUN solutions need pandas and scikit-learn. They are
  skipped where those are not installed (the stdlib-only CI job) and run
  for real in the weekly data workflow's generate job.

No network, no Kaggle, no credentials.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import random
import shutil
from pathlib import Path

import pytest

import weekly_data
from src.data.dataset_validation import validate_record
from src.data.solution_templates import (
    ALLOWED_IMPORT_ROOTS,
    STRATEGIES,
    STRATEGY_CATEGORY,
    TaskView,
    render_solution,
)
from src.data.synthetic_tasks import (
    FAMILIES,
    ID_PREFIX,
    KIND_METRICS,
    LICENSE,
    MAX_ROW_CHARS,
    PROVENANCE_MARKER,
    SOURCE_URL,
    TASK_ID_PATTERN,
    build_task,
    current_week,
    parse_week,
)
from src.data.weekly_merge import (
    MergeError,
    bump_config_version,
    check_new_row,
    current_config_version,
    merge_weekly_rows,
)

ROOT = Path(__file__).resolve().parent.parent
HAS_SKLEARN = all(
    importlib.util.find_spec(name) is not None for name in ("sklearn", "pandas", "numpy")
)
needs_sklearn = pytest.mark.skipif(
    not HAS_SKLEARN, reason="pandas and scikit-learn are needed to run solutions"
)

WEEK = "2026-W51"
NOW = dt.datetime(2026, 12, 15, 8, 0, tzinfo=dt.timezone.utc)


def _held_out() -> list[str]:
    manifest = json.loads((ROOT / "evaluation" / "benchmark_manifest.json").read_text())
    return [item["id"] for item in manifest["held_out_competitions"]]


def _schema_fields() -> set[str]:
    schema = json.loads((ROOT / "data" / "schemas" / "trajectory.schema.json").read_text())
    return set(schema["properties"])


# --- synthetic tasks ---------------------------------------------------------


def test_week_labels():
    assert parse_week("2026-W51") == (2026, 51)
    assert current_week(dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)) == "2026-W51"
    # ISO years: 1 January 2027 still belongs to week 53 of 2026.
    assert current_week(dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc)) == "2026-W53"
    for bad in ("2026-51", "2026-W00", "2026-W54", "W51", ""):
        with pytest.raises(ValueError):
            parse_week(bad)


def test_task_is_deterministic_and_varies():
    first, again = build_task(WEEK, 3), build_task(WEEK, 3)
    assert first.sha256() == again.sha256()
    assert first.competition_id == again.competition_id
    assert build_task(WEEK, 4).sha256() != first.sha256()
    assert build_task("2026-W52", 3).sha256() != first.sha256()


def test_tasks_have_valid_shape_and_never_use_held_out_ids():
    held_out = set(_held_out())
    seen_ids = set()
    kinds = set()
    for index in range(36):
        task = build_task(WEEK, index)
        assert task.competition_id.startswith(ID_PREFIX)
        assert TASK_ID_PATTERN.match(task.competition_id)
        assert task.competition_id not in held_out
        assert not any(held in task.competition_id for held in held_out)
        assert task.competition_id not in seen_ids
        seen_ids.add(task.competition_id)
        assert task.metric in KIND_METRICS[task.kind]
        assert task.header[-1] == task.target
        assert len(set(task.header)) == len(task.header)
        assert 800 <= len(task.rows) <= 2400
        assert all(len(row) == len(task.header) for row in task.rows)
        targets = [float(row[-1]) for row in task.rows]  # always numeric
        if task.kind == "binary":
            assert set(targets) == {0.0, 1.0}
            assert 0.15 < sum(targets) / len(targets) < 0.55
        if task.kind == "positive":
            assert min(targets) >= 0
        if task.id_column:
            ids = [row[0] for row in task.rows]
            assert task.header[0] == task.id_column and len(set(ids)) == len(ids)
        if task.date_column:
            assert task.split == "chronological" and task.task_type == "time_series"
            dates = [row[task.header.index(task.date_column)] for row in task.rows]
            assert dates == sorted(dates)
        kinds.add(task.kind)
    # One week's first 12 tasks cover every family once.
    assert {build_task(WEEK, i).family for i in range(len(FAMILIES))} == {
        family["slug"] for family in FAMILIES
    }
    assert kinds == set(KIND_METRICS)


def test_task_index_bounds():
    with pytest.raises(ValueError):
        build_task(WEEK, -1)
    with pytest.raises(ValueError):
        build_task(WEEK, 1000)


# --- solution templates (static) -------------------------------------------


def _views():
    for kind, metrics in KIND_METRICS.items():
        for metric in metrics:
            for id_column in ("row_id", None):
                for date_column in ("day", None):
                    yield TaskView(
                        target="y",
                        kind=kind,
                        metric=metric,
                        id_column=id_column,
                        date_column=date_column,
                        numeric_columns=("a", "b"),
                        categorical_columns=("c",),
                    )


def test_every_template_parses_and_imports_only_allowed_modules():
    count = 0
    for view in _views():
        for strategy in STRATEGIES:
            for seed in range(4):
                solution = render_solution(view, strategy, random.Random(seed))
                tree = ast.parse(solution.code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        roots = [alias.name.split(".")[0] for alias in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        roots = [(node.module or "").split(".")[0]]
                    else:
                        continue
                    assert set(roots) <= set(ALLOWED_IMPORT_ROOTS)
                assert 'to_csv("predictions.csv", index=False)' in solution.code
                assert '"train_local.csv"' in solution.code and '"val.csv"' in solution.code
                assert solution.category == STRATEGY_CATEGORY[strategy]
                assert solution.reasoning_summary.strip()
                if view.metric == "rmsle":
                    assert "np.log1p" in solution.code and "np.expm1" in solution.code
                if view.metric == "roc_auc":
                    assert "predict_proba" in solution.code
                count += 1
    assert count == 7 * 2 * 2 * 6 * 4


def _prepare_function(code: str):
    """The ``prepare`` function of a rendered solution, ready to call.

    Only the constants and ``prepare`` itself are taken from the script,
    so this needs pandas but not scikit-learn.
    """
    import numpy as np
    import pandas as pd

    tree = ast.parse(code)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "prepare":
            keep.append(node)
        elif isinstance(node, ast.Assign):
            try:
                ast.literal_eval(node.value)
            except ValueError:
                continue
            keep.append(node)
    namespace = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<solution>", "exec"), namespace)
    return namespace["prepare"]


def test_every_template_drops_the_target_only_where_it_is_present():
    # val.csv has no target column; a plain drop of it would raise KeyError.
    for view in _views():
        for strategy in STRATEGIES:
            code = render_solution(view, strategy, random.Random(0)).code
            assert 'errors="ignore"' in code.split("def prepare(df):")[1].split("\n")[1]


@pytest.mark.parametrize("index", range(8))
def test_template_prepare_accepts_val_csv_without_the_target(tmp_path, index):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    from src.data.weekly_rows import _no_download, _task_view
    from src.evaluation.solver import CompetitionSolver

    task = build_task(WEEK, index)
    task.write_csv(tmp_path / task.competition_id / "train.csv")
    solver = CompetitionSolver(generate=None, data_root=tmp_path, downloader=_no_download)
    meta = solver._prepare_split(task.competition_id, task.spec)
    read_kwargs = {"dtype": {task.id_column: str}} if task.id_column else {}
    train = pd.read_csv(meta["work_dir"] / "train_local.csv", **read_kwargs)
    val = pd.read_csv(meta["work_dir"] / "val.csv", **read_kwargs)
    assert task.target in train.columns and task.target not in val.columns

    view = _task_view(task, meta)
    for strategy in STRATEGIES:
        code = render_solution(view, strategy, random.Random(0)).code
        prepare = _prepare_function(code)
        x_train, x_val = prepare(train), prepare(val)
        assert list(x_val.columns) == list(x_train.columns)
        assert task.target not in x_val.columns
        assert len(x_val) == meta["n_val_rows"] == len(val)


def test_unknown_strategy_is_refused():
    view = next(_views())
    with pytest.raises(ValueError):
        render_solution(view, "magic", random.Random(0))


# --- merge step (standard library only) ----------------------------------------


def _row(index: int, **overrides) -> dict:
    """A hand-made valid row (nothing is executed in these tests)."""
    code = (
        "import pandas as pd\n"
        "from sklearn.linear_model import Ridge\n"
        f"ALPHA = {index + 1}\n"
        'val = pd.read_csv("val.csv")\n'
        'pd.DataFrame({"id": range(len(val)), "prediction": 0.0})'
        '.to_csv("predictions.csv", index=False)\n'
    )
    row = {
        "competition_id": f"akarui-synth-2026w51-{index:02d}-telecom-churn",
        "source_url": SOURCE_URL,
        "dataset_provenance": f"{PROVENANCE_MARKER}: test row {index}.",
        "license": LICENSE,
        "task_description": f"You are solving task number {index}.",
        "input_schema": {"features": ["a"], "has_time_column": False},
        "target_definition": "Column 'y'.",
        "evaluation_metric": "rmse",
        "training_validation_strategy": "80/20 local split.",
        "reasoning_summary": "A linear baseline.",
        "generated_code": code,
        "execution_environment": "test",
        "execution_output": "wrote predictions.csv with 10 rows",
        "errors_and_debugging": [],
        "validation_score": 1.25,
        "final_outcome": "Valid predictions.csv.",
        "category": "submission_workflows",
        "dataset_version": "pending",
        "collected_at": "2026-12-15T08:00:00Z",
    }
    row.update(overrides)
    return row


@pytest.fixture()
def repo(tmp_path):
    """A copy of the real data, config and manifests to merge into."""
    for relative in ("data", "configs", "evaluation"):
        shutil.copytree(ROOT / relative, tmp_path / relative)
    return tmp_path


def _merge(repo: Path, rows: list[dict], **kwargs) -> dict:
    new_path = repo / "new_rows.jsonl"
    new_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return merge_weekly_rows(
        new_rows_path=new_path,
        train_path=repo / "data" / "train.jsonl",
        config_path=repo / "configs" / "base.yaml",
        manifests_dir=repo / "data" / "manifests",
        benchmark_path=repo / "evaluation" / "benchmark_manifest.json",
        schema_path=repo / "data" / "schemas" / "trajectory.schema.json",
        week=WEEK,
        now=NOW,
        **kwargs,
    )


def _snapshot(repo: Path) -> dict:
    return {
        str(path.relative_to(repo)): path.read_bytes()
        for path in sorted(repo.rglob("*"))
        if path.is_file() and path.name != "new_rows.jsonl"
    }


def test_the_template_row_is_valid():
    assert validate_record(_row(0)) == []
    assert check_new_row(_row(0), _held_out(), _schema_fields()) == []


def test_merge_appends_rows_and_writes_the_next_version(repo):
    train = repo / "data" / "train.jsonl"
    before = train.read_bytes()
    rows_before = len(before.splitlines())
    config_before = (repo / "configs" / "base.yaml").read_text()
    _, version_before = current_config_version(config_before)

    report = _merge(repo, [_row(0), _row(1), _row(2)])

    new_version = f"v{version_before + 1}"
    assert report["added"] == 3 and report["written"] is True
    assert report["rows_before"] == rows_before
    assert report["rows_after"] == rows_before + 3
    assert report["dataset_version"] == new_version

    after = train.read_bytes()
    assert after.startswith(before), "existing rows must be kept byte for byte"
    added = [json.loads(line) for line in after[len(before):].decode().splitlines()]
    assert [row["competition_id"] for row in added] == [
        _row(i)["competition_id"] for i in range(3)
    ]
    assert all(row["dataset_version"] == new_version for row in added)
    assert all(validate_record(row) == [] for row in added)

    sha = hashlib.sha256(after).hexdigest()
    manifest = json.loads((repo / "data" / "manifests" / f"{new_version}.json").read_text())
    schema = json.loads((ROOT / "data" / "schemas" / "manifest.schema.json").read_text())
    assert set(schema["required"]) <= set(manifest)
    assert set(manifest) <= set(schema["properties"])
    assert manifest["dataset_version"] == new_version
    assert manifest["sha256"] == sha == report["sha256"]
    assert manifest["record_counts"]["total"] == rows_before + 3
    assert sum(v for k, v in manifest["record_counts"].items() if k != "total") == rows_before + 3
    assert set(manifest["record_counts"]) <= set(schema["properties"]["record_counts"]["properties"])
    assert manifest["excluded_competitions"] == _held_out()
    previous = json.loads(
        (repo / "data" / "manifests" / f"v{version_before}.json").read_text()
    )
    assert manifest["sources"][:-1] == previous["sources"]
    source = manifest["sources"][-1]
    assert source["source_url"] == SOURCE_URL and source["license"] == LICENSE
    assert source["sha256"] == hashlib.sha256(after[len(before):]).hexdigest()
    assert set(source) <= set(schema["properties"]["sources"]["items"]["properties"])

    build = json.loads(
        (repo / "data" / "manifests" / f"{new_version}-build.json").read_text()
    )
    assert build["record_count"] == rows_before + 3 and build["sha256"] == sha
    assert len(build["source_hashes"]) == rows_before + 3
    assert LICENSE in build["licenses"]

    config_after = (repo / "configs" / "base.yaml").read_text()
    changed = [
        (old, new)
        for old, new in zip(config_before.splitlines(), config_after.splitlines())
        if old != new
    ]
    assert changed == [(f'  version: "v{version_before}"', f'  version: "{new_version}"')]
    assert len(config_before.splitlines()) == len(config_after.splitlines())
    assert not list(repo.rglob("*.tmp"))


def test_merged_file_still_passes_the_kernel_packaging_check(repo):
    import package_kernel

    _merge(repo, [_row(0), _row(1)])
    stats = package_kernel.validate_train_file(
        repo / "data" / "train.jsonl", set(_held_out())
    )
    assert stats  # raises on any problem


def test_merge_twice_is_harmless(repo):
    _merge(repo, [_row(0), _row(1)])
    snapshot = _snapshot(repo)
    report = _merge(repo, [_row(0), _row(1)])
    assert report["added"] == 0 and report["written"] is False
    assert [d["reason"] for d in report["duplicates"]] == ["task", "task"]
    assert _snapshot(repo) == snapshot


def test_duplicate_code_and_duplicate_task_are_dropped(repo):
    same_code = _row(1, generated_code=_row(0)["generated_code"])
    same_task = _row(2, competition_id=_row(0)["competition_id"],
                     task_description=_row(0)["task_description"])
    report = _merge(repo, [_row(0), same_code, same_task, _row(3)])
    assert report["added"] == 2
    assert sorted(d["reason"] for d in report["duplicates"]) == ["code", "task"]


def test_dry_run_writes_nothing(repo):
    snapshot = _snapshot(repo)
    report = _merge(repo, [_row(0)], dry_run=True)
    assert report["added"] == 1 and report["written"] is False
    assert _snapshot(repo) == snapshot


def test_total_cap_stops_growth(repo):
    rows_before = len((repo / "data" / "train.jsonl").read_bytes().splitlines())
    report = _merge(repo, [_row(i) for i in range(5)], max_total=rows_before + 2)
    assert report["added"] == 2 and report["dropped_over_cap"] == 3
    snapshot = _snapshot(repo)
    report = _merge(repo, [_row(i) for i in range(5, 8)], max_total=rows_before + 2)
    assert report["added"] == 0 and report["written"] is False
    assert _snapshot(repo) == snapshot


BAD_ROWS = {
    "held-out competition id": {"competition_id": "titanic"},
    "not a synthetic id": {"competition_id": "adult-census-income"},
    "held-out id in the task text": {
        "task_description": "You are solving the Kaggle competition 'spaceship-titanic'."
    },
    "unknown field": {"messages": [{"role": "user", "content": "hi"}]},
    "forbidden pattern": {"reasoning_summary": "Uses the private leaderboard labels."},
    "wrong license": {"license": "unknown"},
    "wrong source": {"source_url": "https://example.com/data.csv"},
    "not marked internal": {"dataset_provenance": "Downloaded from somewhere."},
    "no score": {"validation_score": None},
    "bad category": {"category": "other"},
    "code does not parse": {"generated_code": "def broken(:\n  predictions.csv"},
    "imports os": {"generated_code": 'import os\nopen("predictions.csv", "w")\n'},
    "imports subprocess": {
        "generated_code": 'from subprocess import run\nopen("predictions.csv", "w")\n'
    },
    "imports requests": {
        "generated_code": 'import pandas as pd, requests\nopen("predictions.csv", "w")\n'
    },
    "no predictions file": {"generated_code": "import pandas as pd\nprint(1)\n"},
    "empty code": {"generated_code": "   "},
    "too long": {"task_description": "x" * (MAX_ROW_CHARS + 1)},
    "missing field": {"final_outcome": None},
}


@pytest.mark.parametrize("name", sorted(BAD_ROWS))
def test_one_bad_row_rejects_the_whole_batch(repo, name):
    bad = _row(1, **BAD_ROWS[name])
    if name == "missing field":
        del bad["final_outcome"]
    snapshot = _snapshot(repo)
    with pytest.raises(MergeError) as error:
        _merge(repo, [_row(0), bad, _row(2)])
    assert "new row 2" in str(error.value)
    assert _snapshot(repo) == snapshot, "a rejected batch must leave every file untouched"


def test_malformed_batch_file_is_rejected(repo):
    snapshot = _snapshot(repo)
    new_path = repo / "new_rows.jsonl"
    new_path.write_text(json.dumps(_row(0)) + "\n{not json\n[1, 2]\n", encoding="utf-8")
    with pytest.raises(MergeError) as error:
        merge_weekly_rows(
            new_rows_path=new_path,
            train_path=repo / "data" / "train.jsonl",
            config_path=repo / "configs" / "base.yaml",
            manifests_dir=repo / "data" / "manifests",
            benchmark_path=repo / "evaluation" / "benchmark_manifest.json",
            schema_path=repo / "data" / "schemas" / "trajectory.schema.json",
            week=WEEK,
        )
    assert "line 2" in str(error.value) and "line 3" in str(error.value)
    assert _snapshot(repo) == snapshot


def test_oversized_batch_is_rejected(repo):
    snapshot = _snapshot(repo)
    with pytest.raises(MergeError):
        _merge(repo, [_row(i) for i in range(4)], max_new=3)
    assert _snapshot(repo) == snapshot


def test_missing_previous_manifest_is_rejected(repo):
    config = (repo / "configs" / "base.yaml").read_text()
    _, version = current_config_version(config)
    (repo / "data" / "manifests" / f"v{version}.json").unlink()
    with pytest.raises(MergeError):
        _merge(repo, [_row(0)])


def test_version_never_reuses_an_existing_manifest_number(repo):
    config = (repo / "configs" / "base.yaml").read_text()
    _, version = current_config_version(config)
    (repo / "data" / "manifests" / f"v{version + 4}.json").write_text("{}")
    report = _merge(repo, [_row(0)])
    assert report["dataset_version"] == f"v{version + 5}"


def test_config_version_bump_touches_one_line():
    text = (
        "model:\n  version: \"v9\"\n"
        "dataset:\n  version: \"v3\"  # data\n  train_file: data/train.jsonl\n"
        "other:\n  version: \"v7\"\n"
    )
    assert current_config_version(text) == (3, 3)
    bumped = bump_config_version(text, 4)
    assert bumped == text.replace('version: "v3"', 'version: "v4"')
    with pytest.raises(MergeError):
        current_config_version("dataset:\n  train_file: x\nother:\n  version: \"v1\"\n")


def test_cli_merge_reports_and_fails_closed(repo, capsys, tmp_path):
    new_path = repo / "new_rows.jsonl"
    new_path.write_text(json.dumps(_row(0)) + "\n", encoding="utf-8")
    outputs = tmp_path / "gh_output.txt"
    common = [
        "--week", WEEK,
        "--train", str(repo / "data" / "train.jsonl"),
        "--config", str(repo / "configs" / "base.yaml"),
        "--manifests", str(repo / "data" / "manifests"),
        "--benchmark", str(repo / "evaluation" / "benchmark_manifest.json"),
        "--schema", str(repo / "data" / "schemas" / "trajectory.schema.json"),
        "--github-output", str(outputs),
    ]
    assert weekly_data.main(["merge", "--new", str(new_path), *common]) == 0
    written = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    assert written["added"] == "1" and written["written"] == "true"
    assert written["dataset_version"].startswith("v")

    new_path.write_text(json.dumps(_row(5, competition_id="titanic")) + "\n", encoding="utf-8")
    snapshot = _snapshot(repo)
    assert weekly_data.main(["merge", "--new", str(new_path), *common]) == 1
    assert "nothing written" in capsys.readouterr().err
    assert _snapshot(repo) == snapshot


def test_cli_generate_rejects_bad_arguments(tmp_path):
    out = str(tmp_path / "rows.jsonl")
    assert weekly_data.main(["generate", "--week", "nope", "--out", out]) == 1
    assert weekly_data.main(["generate", "--count", "0", "--out", out]) == 1
    assert weekly_data.main(["generate", "--count", "500", "--out", out]) == 1


# --- workflow contract -----------------------------------------------------------


def test_workflow_keeps_generated_code_away_from_the_push_token():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "weekly-data.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    generate, merge = workflow["jobs"]["generate"], workflow["jobs"]["merge"]
    assert generate["permissions"] == {"contents": "read"}
    assert merge["permissions"] == {"contents": "write"}
    assert merge["needs"] == "generate"
    generate_text = json.dumps(generate)
    assert "secrets." not in json.dumps(workflow)
    assert "git push" not in generate_text
    checkout = next(s for s in generate["steps"] if "checkout" in s.get("uses", ""))
    assert checkout["with"]["persist-credentials"] is False
    merge_runs = " ".join(step.get("run", "") for step in merge["steps"])
    assert "weekly_data.py merge" in merge_runs
    assert "weekly_data.py generate" not in merge_runs and "pip install" not in merge_runs
    push_step = next(s for s in merge["steps"] if "git push" in s.get("run", ""))
    assert "pull_request" in push_step["if"] and "refs/heads/main" in push_step["if"]
    # Tuesday, the day before the Wednesday training trigger.
    triggers = workflow.get("on") or workflow.get(True)
    assert triggers["schedule"] == [{"cron": "0 8 * * 2"}]
    training = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "weekly-training.yml").read_text()
    )
    training_triggers = training.get("on") or training.get(True)
    assert training_triggers["schedule"] == [{"cron": "0 8 * * 3"}]


# --- real execution (needs pandas + scikit-learn) ---------------------------------


def _find_task(predicate, limit=200):
    for index in range(limit):
        task = build_task(WEEK, index)
        if predicate(task):
            return task
    raise AssertionError("no matching synthetic task found")


@needs_sklearn
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "metric,timed",
    [
        ("roc_auc", False),
        ("accuracy", False),
        ("f1", False),
        ("rmse", False),
        ("rmsle", False),
        ("rmsle", True),
        ("roc_auc", True),
    ],
)
def test_each_strategy_runs_and_beats_the_reference(tmp_path, strategy, metric, timed):
    from src.data.weekly_rows import solve_task

    task = _find_task(
        lambda t: t.metric == metric and (t.date_column is not None) == timed
    )
    row, attempts = solve_task(task, tmp_path, strategies=[strategy], collected_at=None)
    assert row is not None, attempts
    assert attempts == [{"strategy": strategy, "status": "accepted", "score": row["validation_score"]}]
    assert validate_record(row) == []
    assert row["category"] == STRATEGY_CATEGORY[strategy]
    assert row["errors_and_debugging"] == []
    assert "wrote predictions.csv" in row["execution_output"]
    assert check_new_row(
        {**row, "dataset_version": "v1"}, _held_out(), _schema_fields()
    ) == []


@needs_sklearn
def test_multiclass_and_no_id_tasks_run(tmp_path):
    from src.data.weekly_rows import solve_task

    multiclass = _find_task(lambda t: t.kind == "multiclass")
    no_id = _find_task(lambda t: t.id_column is None and t.date_column is None)
    for task in (multiclass, no_id):
        for strategy in ("blend", "cv_select"):
            row, attempts = solve_task(task, tmp_path, strategies=[strategy])
            assert row is not None, attempts


def test_weekly_row_cannot_be_built_from_copied_answers(tmp_path, monkeypatch):
    """Standard library only, so this also runs where pandas is absent."""
    from src.data import weekly_rows
    from src.data.solution_templates import Solution

    task = _find_task(lambda t: t.metric == "rmse" and t.id_column is not None)

    def solution(prediction: str) -> str:
        return (
            "import csv\n"
            "with open('val.csv', newline='') as f:\n"
            "    rows = list(csv.DictReader(f))\n"
            "with open('predictions.csv', 'w', newline='') as f:\n"
            "    w = csv.writer(f)\n"
            "    w.writerow(['id', 'prediction'])\n"
            "    for r in rows:\n"
            f"        w.writerow([r[{task.id_column!r}], {prediction}])\n"
        )

    codes = {
        "linear": solution(f"r[{task.target!r}]"),  # copy the answer
        "boost": solution("0.0"),  # honest, but no better than the reference
    }
    monkeypatch.setattr(
        weekly_rows, "render_solution",
        lambda view, strategy, rng: Solution(
            strategy, "submission_workflows", codes[strategy], "x"
        ),
    )
    row, attempts = weekly_rows.solve_task(task, tmp_path, strategies=["linear", "boost"])
    assert row is None
    # Copying the target used to give a perfect score and a kept row.
    assert attempts[0]["score"] is None
    assert "exit code 1" in attempts[0]["reason"] and "KeyError" in attempts[0]["reason"]
    # The honest attempt is still measured against the held-back answers.
    assert attempts[1]["score"] is not None and attempts[1]["score"] > 0
    assert "does not beat" in attempts[1]["reason"]

    work_dir = tmp_path / task.competition_id / "work"
    with (work_dir / "val.csv").open(newline="") as handle:
        assert task.target not in handle.readline().strip().split(",")


@needs_sklearn
def test_row_uses_the_benchmark_prompt_and_measured_score(tmp_path):
    from src.data.weekly_rows import solve_task
    from src.evaluation.solver import CompetitionSolver, build_prompt, extract_code
    from src.training.sft import _record_to_text

    task = build_task(WEEK, 0)
    row, _ = solve_task(task, tmp_path, strategies=["boost"])
    assert row is not None

    solver = CompetitionSolver(generate=None, data_root=tmp_path)
    meta = solver._prepare_split(task.competition_id, task.spec)
    prompt = build_prompt(
        task.competition_id,
        task.spec,
        target_column=meta["target_column"],
        id_column=meta["id_column"],
        columns=meta["header"],
        column_types=meta["column_types"],
        n_train_rows=meta["n_train_rows"],
        n_val_rows=meta["n_val_rows"],
        sample_rows=meta["sample_rows"],
        files=["train_local.csv", "val.csv"],
    )
    assert row["task_description"] == prompt
    assert "Reply with only the Python code" in prompt

    # The score in the row is the solver's own score of the file the code wrote.
    score, valid, _ = solver._score_predictions(
        task.spec, meta, meta["work_dir"] / "predictions.csv"
    )
    assert valid and score == row["validation_score"]

    # What the model is trained to answer is code the benchmark can extract.
    class Tokenizer:
        chat_template = "stub"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            assert [m["role"] for m in messages] == ["user", "assistant"]
            assert messages[0]["content"] == prompt
            return messages[1]["content"]

    answer = _record_to_text(row, Tokenizer())
    assert answer.startswith(row["reasoning_summary"])
    assert extract_code(answer) == row["generated_code"]


@needs_sklearn
def test_failed_attempt_is_recorded_and_next_strategy_is_tried(tmp_path, monkeypatch):
    from src.data import weekly_rows
    from src.data.solution_templates import Solution

    real_render = weekly_rows.render_solution

    def render(view, strategy, rng):
        if strategy == "linear":
            return Solution(strategy, STRATEGY_CATEGORY[strategy],
                            'raise SystemExit("boom")\n', "Broken on purpose.")
        return real_render(view, strategy, rng)

    monkeypatch.setattr(weekly_rows, "render_solution", render)
    task = build_task(WEEK, 0)
    row, attempts = weekly_rows.solve_task(task, tmp_path, strategies=["linear", "boost"])
    assert [a["status"] for a in attempts] == ["rejected", "accepted"]
    assert "exit code 1" in attempts[0]["reason"]
    assert row["category"] == STRATEGY_CATEGORY["boost"]
    assert len(row["errors_and_debugging"]) == 1
    assert "Attempt 1 (linear)" in row["errors_and_debugging"][0]

    # Every attempt failing means no row, not a made-up one.
    row, attempts = weekly_rows.solve_task(task, tmp_path, strategies=["linear"])
    assert row is None and attempts[0]["status"] == "rejected"


@needs_sklearn
def test_solution_that_does_not_beat_the_reference_is_not_kept(tmp_path, monkeypatch):
    from src.data import weekly_rows
    from src.data.solution_templates import Solution

    constant = (
        "import pandas as pd\n"
        'val = pd.read_csv("val.csv")\n'
        'pd.DataFrame({"id": range(len(val)), "prediction": 0.5})'
        '.to_csv("predictions.csv", index=False)\n'
    )
    monkeypatch.setattr(
        weekly_rows, "render_solution",
        lambda view, strategy, rng: Solution(strategy, "submission_workflows", constant, "x"),
    )
    task = _find_task(lambda t: t.metric == "roc_auc" and t.id_column is None)
    row, attempts = weekly_rows.solve_task(task, tmp_path, strategies=["linear"])
    assert row is None
    assert "does not beat" in attempts[0]["reason"]


@needs_sklearn
def test_generate_then_merge_end_to_end(repo, tmp_path):
    from src.data.weekly_rows import generate_rows, write_rows

    # Use a dedicated future week so this test never collides with real
    # weekly rows already committed to data/train.jsonl (2026-W51 landed
    # on 2026-12-16 and deduplicated all 6 generated rows to added=0).
    test_week = "2099-W01"
    rows, report = generate_rows(test_week, 6, tmp_path / "work", now=NOW)
    assert report["kept"] == len(rows) == 6
    assert {row["category"] for row in rows} == set(STRATEGY_CATEGORY.values())
    again, _ = generate_rows(test_week, 6, tmp_path / "work2", now=NOW)
    assert [r["generated_code"] for r in again] == [r["generated_code"] for r in rows]
    assert [r["task_description"] for r in again] == [r["task_description"] for r in rows]
    assert [r["validation_score"] for r in again] == [r["validation_score"] for r in rows]

    new_path = write_rows(rows, repo / "new_rows.jsonl")
    rows_before = len((repo / "data" / "train.jsonl").read_bytes().splitlines())
    report = merge_weekly_rows(
        new_rows_path=new_path,
        train_path=repo / "data" / "train.jsonl",
        config_path=repo / "configs" / "base.yaml",
        manifests_dir=repo / "data" / "manifests",
        benchmark_path=repo / "evaluation" / "benchmark_manifest.json",
        schema_path=repo / "data" / "schemas" / "trajectory.schema.json",
        week=test_week,
        now=NOW,
    )
    assert report["added"] == 6 and report["rows_after"] == rows_before + 6
