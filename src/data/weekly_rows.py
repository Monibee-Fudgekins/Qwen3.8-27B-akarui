"""Generate the weekly batch of new training rows.

For every synthetic task (``src.data.synthetic_tasks``) this module

1. writes the task's ``train.csv`` and lets the **benchmark solver's own
   code** split it and build the prompt
   (``CompetitionSolver._prepare_split`` and ``build_prompt``), so the
   ``task_description`` of a row is exactly the kind of prompt the model
   is scored on;
2. writes a solution script from a committed template
   (``src.data.solution_templates``);
3. **runs that script for real** in ``src.agent.executor.Executor`` and
   scores its ``predictions.csv`` with the solver's own scorer;
4. keeps the row only when the submission is valid and beats the
   trivial reference predictor by :data:`MIN_GAIN`.

``execution_output`` and ``validation_score`` in a row are therefore
measured, never guessed. A script that fails is tried again with the
next strategy (up to :data:`MAX_ATTEMPTS`); what failed is recorded in
``errors_and_debugging``.

Security: the only code executed here is code written by the committed
templates. It runs in the executor sandbox (credential-scrubbed
environment, own working directory, time and memory limits). The weekly
workflow runs this module in a job with a read-only token and no
secrets; the job that commits rows never executes any of them.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import random
import shutil
from importlib import metadata
from pathlib import Path

from src.agent.executor import Executor
from src.data.solution_templates import (
    STRATEGIES,
    TaskView,
    render_solution,
)
from src.data.synthetic_tasks import (
    LICENSE,
    MAX_ROW_CHARS,
    PROVENANCE_MARKER,
    SOURCE_URL,
    SyntheticTask,
    build_task,
    parse_week,
)
from src.data.trajectory_generator import generate_trajectory
from src.evaluation.solver import (
    METRIC_DIRECTIONS,
    CompetitionSolver,
    _reference_predict,
    build_prompt,
    compute_metric,
    extract_code,
)

#: A solution must beat the trivial reference by this factor
#: (score / reference when higher is better, reference / score otherwise).
MIN_GAIN = 1.05
#: Strategies tried per task before the task is skipped.
MAX_ATTEMPTS = 3
#: Sandbox budget per solution. The benchmark allows 600 s; these tables
#: are small, so a script that needs more than this is not worth keeping.
EXECUTION_TIMEOUT_S = 180
EXECUTION_MEMORY_MB = 4096
#: Longest stdout kept in ``execution_output``.
MAX_OUTPUT_CHARS = 1500

#: Placeholder version; the merge step stamps the real one.
PENDING_VERSION = "pending"


def _no_download(competition_id: str, dest_dir: Path) -> Path:
    raise RuntimeError(
        f"synthetic task {competition_id} must not download anything"
    )


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def execution_environment() -> str:
    """Describe where the solutions ran (measured, not assumed)."""
    return (
        f"Python {platform.python_version()}, pandas {_package_version('pandas')}, "
        f"numpy {_package_version('numpy')}, "
        f"scikit-learn {_package_version('scikit-learn')}; "
        f"src.agent.executor sandbox, timeout {EXECUTION_TIMEOUT_S} s, "
        f"memory {EXECUTION_MEMORY_MB} MB, credentials scrubbed from the environment"
    )


def _gain(metric: str, score: float, reference: float) -> float:
    """How much better than the reference a score is (>1 is better)."""
    if METRIC_DIRECTIONS[metric] == "higher_is_better":
        if reference <= 0:
            return float("inf") if score > 0 else 0.0
        return score / reference
    if score <= 0:
        return float("inf")
    return reference / score


def _task_view(task: SyntheticTask, meta: dict) -> TaskView:
    """Columns as the prompt's schema shows them (int/float vs string)."""
    skip = {meta["target_column"], meta["id_column"], task.date_column}
    numeric, categorical = [], []
    for name in meta["header"]:
        if name in skip:
            continue
        if meta["column_types"].get(name, "string") in ("int", "float"):
            numeric.append(name)
        else:
            categorical.append(name)
    return TaskView(
        target=meta["target_column"],
        kind=task.kind,
        metric=task.metric,
        id_column=meta["id_column"],
        date_column=task.date_column,
        numeric_columns=tuple(numeric),
        categorical_columns=tuple(categorical),
    )


def _target_definition(task: SyntheticTask) -> str:
    kind_text = {
        "binary": "binary label (0 or 1)",
        "multiclass": "class label (small integers)",
        "regression": "real-valued target",
        "positive": "non-negative, right-skewed target",
    }[task.kind]
    return (
        f"Column '{task.target}': {kind_text}. Scored with {task.metric} on "
        "the local validation split."
    )


def _split_text(task: SyntheticTask, meta: dict) -> str:
    how = {
        "stratified": "stratified by the target",
        "random": "random",
        "chronological": "chronological (the last 20% of rows by time)",
    }[task.split]
    return (
        f"80/20 local split made by the benchmark solver, {how}, seed 42 "
        f"(train_local.csv n={meta['n_train_rows']}, val.csv n={meta['n_val_rows']}). "
        "The solution fits on train_local.csv only."
    )


def solve_task(
    task: SyntheticTask,
    work_root: str | Path,
    *,
    strategies: tuple[str, ...] | list[str],
    collected_at: str | None = None,
) -> tuple[dict | None, list[dict]]:
    """Solve one task; returns ``(row or None, attempts)``.

    ``strategies`` are tried in order. Each attempt dict records the
    strategy, whether it ran, its score and why it was rejected.
    """
    work_root = Path(work_root)
    comp_dir = work_root / task.competition_id
    if comp_dir.exists():
        shutil.rmtree(comp_dir)
    task.write_csv(comp_dir / "train.csv")

    solver = CompetitionSolver(
        generate=None,
        data_root=work_root,
        downloader=_no_download,
        execution_timeout_s=EXECUTION_TIMEOUT_S,
        execution_memory_mb=EXECUTION_MEMORY_MB,
    )
    spec = task.spec
    meta = solver._prepare_split(task.competition_id, spec)
    work_dir: Path = meta["work_dir"]

    prompt = build_prompt(
        task.competition_id,
        spec,
        target_column=meta["target_column"],
        id_column=meta["id_column"],
        columns=meta["header"],
        column_types=meta["column_types"],
        n_train_rows=meta["n_train_rows"],
        n_val_rows=meta["n_val_rows"],
        sample_rows=meta["sample_rows"],
        files=["train_local.csv", "val.csv"],
    )

    y_true = [float(row[meta["target_idx"]]) for row in meta["val_rows"]]
    reference_preds = _reference_predict(
        spec["reference"],
        train_targets=meta["train_targets"],
        val_rows=meta["val_rows"],
        header=meta["header"],
        target_idx=meta["target_idx"],
    )
    reference_score = compute_metric(task.metric, y_true, reference_preds)

    view = _task_view(task, meta)
    attempts: list[dict] = []
    debugging: list[str] = []
    predictions_path = work_dir / "predictions.csv"

    for attempt_index, strategy in enumerate(list(strategies)[:MAX_ATTEMPTS]):
        rng = random.Random(f"{task.seed_label}:solution:{strategy}")
        solution = render_solution(view, strategy, rng)
        # Take the code the way the benchmark takes it from a reply.
        code = extract_code(f"```python\n{solution.code}```")
        attempt = {"strategy": strategy, "status": "rejected", "score": None}
        attempts.append(attempt)

        if predictions_path.exists():
            predictions_path.unlink()
        executor = Executor(
            work_dir,
            default_timeout_s=EXECUTION_TIMEOUT_S,
            default_memory_mb=EXECUTION_MEMORY_MB,
        )
        result = executor.run_code(code)
        if result.timed_out:
            attempt["reason"] = f"timed out after {EXECUTION_TIMEOUT_S} s"
        elif not result.succeeded:
            tail = (result.stderr or "").strip().splitlines()[-1:] or ["no stderr"]
            attempt["reason"] = f"exit code {result.returncode}: {tail[0][:200]}"
        elif not predictions_path.is_file():
            attempt["reason"] = "ran but wrote no predictions.csv"
        else:
            try:
                score, _valid, clipped = solver._score_predictions(
                    spec, meta, predictions_path
                )
            except ValueError as exc:
                attempt["reason"] = f"invalid submission: {exc}"
            else:
                attempt["score"] = score
                gain = _gain(task.metric, score, reference_score)
                size = len(prompt) + len(solution.reasoning_summary) + len(code)
                if gain < MIN_GAIN:
                    attempt["reason"] = (
                        f"{task.metric} {score:.5f} does not beat the "
                        f"{spec['reference']} reference {reference_score:.5f} "
                        f"by {MIN_GAIN}x"
                    )
                elif size > MAX_ROW_CHARS:
                    attempt["reason"] = f"row text too long ({size} characters)"
                else:
                    attempt["status"] = "accepted"
                    output = (result.stdout or "").strip()[:MAX_OUTPUT_CHARS]
                    outcome = (
                        f"Valid predictions.csv ({meta['n_val_rows']} rows). "
                        f"Measured {task.metric} {score:.5f} on val.csv, against "
                        f"{reference_score:.5f} for the {spec['reference']} "
                        "reference predictor on the same rows."
                    )
                    if clipped:
                        outcome += " Predictions were clipped to the valid range by the scorer."
                    row = generate_trajectory(
                        competition_id=task.competition_id,
                        source_url=SOURCE_URL,
                        dataset_provenance=(
                            f"{PROVENANCE_MARKER}: synthetic tabular task "
                            f"(family {task.family}, seed '{task.seed_label}', table "
                            f"sha256 {task.sha256()}) built by "
                            "src/data/synthetic_tasks.py. The solution was written by "
                            f"the '{strategy}' template in src/data/solution_templates.py "
                            "and executed in the sandbox. No external data and no "
                            "competition data were used."
                        ),
                        license=LICENSE,
                        task_description=prompt,
                        input_schema={
                            "features": [
                                name for name in meta["header"]
                                if name not in (meta["target_column"], meta["id_column"])
                            ],
                            "has_time_column": task.date_column is not None,
                            "column_types": meta["column_types"],
                            "id_column": meta["id_column"],
                            "task_type": task.task_type,
                        },
                        target_definition=_target_definition(task),
                        evaluation_metric=task.metric,
                        training_validation_strategy=_split_text(task, meta),
                        reasoning_summary=solution.reasoning_summary,
                        generated_code=code,
                        execution_environment=execution_environment(),
                        execution_output=output or "(no output)",
                        errors_and_debugging=list(debugging),
                        validation_score=score,
                        final_outcome=outcome,
                        category=solution.category,
                        dataset_version=PENDING_VERSION,
                        collected_at=collected_at,
                    )
                    return row, attempts
        debugging.append(
            f"Attempt {attempt_index + 1} ({strategy}) was not kept: {attempt['reason']}."
        )
    return None, attempts


def strategies_for(week: str, index: int) -> list[str]:
    """Strategy order for a task: rotates so a batch covers all six."""
    _, week_number = parse_week(week)
    start = (index + week_number) % len(STRATEGIES)
    return [STRATEGIES[(start + offset) % len(STRATEGIES)] for offset in range(len(STRATEGIES))]


def generate_rows(
    week: str,
    count: int,
    work_root: str | Path,
    *,
    start_index: int = 0,
    now: _dt.datetime | None = None,
) -> tuple[list[dict], dict]:
    """Generate up to *count* rows for *week*; returns ``(rows, report)``."""
    if count < 1:
        raise ValueError("count must be at least 1")
    parse_week(week)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    collected_at = now.isoformat().replace("+00:00", "Z")
    rows: list[dict] = []
    tasks_report: list[dict] = []
    for index in range(start_index, start_index + count):
        task = build_task(week, index)
        try:
            row, attempts = solve_task(
                task,
                work_root,
                strategies=strategies_for(week, index),
                collected_at=collected_at,
            )
        except Exception as exc:  # noqa: BLE001 - one bad task must not stop the batch
            row, attempts = None, [{"status": "error", "reason": f"{type(exc).__name__}: {exc}"}]
        if row is not None:
            rows.append(row)
        tasks_report.append(
            {
                "competition_id": task.competition_id,
                "metric": task.metric,
                "kept": row is not None,
                "attempts": attempts,
            }
        )
    report = {
        "week": week,
        "start_index": start_index,
        "requested": count,
        "kept": len(rows),
        "skipped": count - len(rows),
        "generated_at": collected_at,
        "execution_environment": execution_environment(),
        "tasks": tasks_report,
    }
    return rows, report


def write_rows(rows: list[dict], path: str | Path) -> Path:
    """Write rows as JSONL (same encoding as the dataset builder)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
