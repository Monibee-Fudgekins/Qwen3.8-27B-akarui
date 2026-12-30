"""Solver for the akarui held-out benchmark (v2: public datasets).

This module turns the benchmark from a ``not_run`` template into
measured scores. It is eval-time only: it never trains on the
held-out datasets and never writes to training data. Benchmark v2
replaced the 12 Kaggle competitions with 12 public Kaggle Datasets
matched by task type: competition data downloads are gated behind
rules acceptance (only 3 of the 12 v1 competitions downloaded
without entering), and Kaggle is used for training only, never for
entering competitions. Public datasets download with the same
token and no rules gate. Internal names (``competition_id`` etc.)
are kept from v1 to limit churn; they now name benchmark tasks.

Pipeline for one benchmark task
-------------------------------
1. **Data.** The task's public Kaggle Dataset is downloaded with
   the Kaggle CLI (auth via ``scripts/kaggle_auth.py``;
   ``KAGGLE_TOKEN`` lives in GitHub secrets only and is never
   printed) and its CSV is normalized to ``train.csv``. The
   download runs in the parent process; generated code never
   sees it.
2. **Local split.** There is no leaderboard and no hidden test
   set. Instead the dataset CSV is split into a fixed
   local train/val split (80/20, seed 42): the model-generated
   solution trains/fits on the local train part and predicts the
   local val part. The val labels are known locally but are kept
   from the solution: ``val.csv`` in its working directory has no
   target column, and the true values sit in a labels file next to
   the working directory, read only by the scorer. Time-series
   tasks use a chronological split (last 20% is val); the
   rest use a deterministic hash-based split, stratified by target
   for classification. The split is a property of (seed, row) only,
   so it is reproducible without storing rows.
3. **Generation.** The loaded model (pinned base, or base + LoRA
   adapter) is prompted once per task with a fixed prompt
   (task description, file listing, column schema, target/id
   columns, metric, expected output format) and generates one
   ``solution.py`` with greedy decoding (``do_sample=False``),
   fixed seed 42, ``max_new_tokens=4096``. The prompt template is
   :func:`build_prompt`; decoding choices are fixed module
   constants so base and candidate runs are comparable.
4. **Execution.** The generated code runs ONLY through
   :class:`src.agent.executor.Executor` (wall-clock timeout,
   address-space limit, restricted working directory, environment
   scrubbed of ``KAGGLE_*`` / ``HF_TOKEN`` / ``AWS_*``). A timeout
   or crash records the task as unmeasured (``status:
   "error"``, null scores) -- never a fake score.
5. **Scoring.** The solution writes ``predictions.csv`` with
   ``id,prediction`` for the val rows. Predictions are validated
   (row count and id set must match val exactly; all values finite)
   and scored with the task's metric, implemented here in
   pure stdlib (no sklearn dependency at import time, so the module
   is testable without the GPU stack).
6. **Normalization / baselines.** The manifest carries no baseline
   scores and none are invented. Instead the solver computes, on
   the SAME local val split, a fixed deterministic reference
   solution per task (see :data:`COMPETITION_SPECS` --
   majority/median predictors, a spam-keyword rule, a constant
   0.5 AUC score). The reference
   never uses the model under test. ``normalized_score`` follows
   :func:`src.evaluation.competition_evaluator._normalized_score`
   semantics: higher-is-better ``score / baseline``,
   lower-is-better ``baseline / score``.

Sandbox limitation (honest note)
--------------------------------
:class:`src.agent.executor.Executor` scrubs credentials from the
child environment and starts the child in its working directory,
but the child runs as the same user with no filesystem isolation:
code that deliberately opens a path outside the working directory
(the downloaded ``train.csv`` one level up, or the val labels file
beside it) can read it. The solver keeps the val answers out of the
working directory and out of the prompt, so a solution that follows
the stated contract never sees them; it cannot stop one that goes
looking. The Executor also does NOT block network access: in the
eval kernel the internet
is on (the base weights are downloaded from Hugging Face), so
generated code could in principle reach the network. The prompt
forbids network/Kaggle-API use, the credentials are scrubbed so
generated code cannot authenticate to Kaggle or Hugging Face, and
generated code is never given the parent's environment -- but
network isolation is a documented limitation, not a guarantee.
Do not rely on the Executor alone for network containment.

Per-task scoring table
----------------------
See :data:`COMPETITION_SPECS`. For each task: the public Kaggle
Dataset (``dataset`` owner/slug) and CSV inside it (``file``),
metric implementation, direction, target/id columns, split kind,
and reference predictor. Every target column is known and
verified against the downloaded CSV header (2026-12-27); there is
no auto-detection in v2. Four targets are strings in the source
CSV (``income``, ``Churn``, ``class``, ``v1``); their spec carries
a ``target_map`` and the split rewrites them to 0/1 before
anything is written, so scoring and references stay numeric and
the generated solution sees the encoded target in
``train_local.csv``.

Tasks that cannot be scored as designed: none categorically.
Elevated risk on the first live run (see
evaluation/evaluation_protocol.md): ``mnist`` (60k x 785 pixels;
a slow model fit may hit the execution timeout) and
``bike-sharing`` (the source CSV carries ``casual`` and
``registered`` columns that sum to the ``cnt`` target -- a
solution that uses them leaks; the reference ignores them, and a
suspiciously perfect score there should be read as leakage, not
skill). A timeout or download failure is recorded unmeasured,
never fabricated, and the gate fails closed.

Leakage guard
------------
:func:`build_solver` (and :func:`run_evaluation` in
``benchmark_runner``) refuse to run when any held-out
benchmark task id appears in the training inputs
(``data/train.jsonl``), using
:func:`src.evaluation.leakage_detection.detect_leakage`. The
solver never writes to training data.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import math
import re
import statistics
import shutil
import subprocess
from pathlib import Path

from src.agent.executor import Executor
from src.evaluation.competition_evaluator import _normalized_score
from src.evaluation.leakage_detection import detect_leakage

# --- fixed determinism / budget constants ---------------------------------

#: Fixed seed for the local split, generation, and any seeded code
#: the solver itself runs. Generated solution code is instructed
#: to use the same seed.
SEED = 42
#: Fraction of the dataset CSV held out as local val.
VAL_FRACTION = 0.2
#: Max new tokens for one solution generation (greedy decoding).
MAX_NEW_TOKENS = 4096
#: Sandboxed execution budget per task (wall clock + memory).
EXECUTION_TIMEOUT_S = 600
EXECUTION_MEMORY_MB = 4096
#: Rows sampled to infer column types for the prompt schema.
SCHEMA_SAMPLE_ROWS = 2000
#: Max characters of sample rows embedded in the prompt.
PROMPT_SAMPLE_CHARS = 2000
#: Max schema lines embedded in the prompt. Wide tables (mnist:
#: 785 pixel columns) otherwise produce a multi-thousand-token
#: prompt whose prefill logits ([1, prompt_len, vocab=248320])
#: OOM a T4 during generation (2026-12-28 baseline eval: tried
#: to allocate 8.51 GiB). Wider schemas are summarized: first
#: and last columns named, the omitted middle counted by type.
#: The generated solution reads the real header from the CSV.
MAX_PROMPT_SCHEMA_COLUMNS = 64

#: Metric string (as written in the manifest) -> canonical metric key.
METRIC_ALIASES = {
    "accuracy": "accuracy",
    "rmsle": "rmsle",
    "rmsle (log rmse)": "rmsle",
    "rmse": "rmse",
    "f1": "f1",
    "roc auc": "roc_auc",
    "roc_auc": "roc_auc",
    "auc": "roc_auc",
}

#: Canonical metric -> direction.
METRIC_DIRECTIONS = {
    "accuracy": "higher_is_better",
    "f1": "higher_is_better",
    "roc_auc": "higher_is_better",
    "rmsle": "lower_is_better",
    "rmse": "lower_is_better",
}

#: Words whose presence predicts the positive (spam) class for
#: the sms-spam keyword reference. Fixed, deterministic,
#: deliberately small -- it is a floor, not a model.
SPAM_KEYWORDS = (
    "free", "win", "winner", "prize", "cash", "claim", "urgent",
    "txt", "text", "call now", "offer", "guaranteed", "credit",
    "loan", "congratulations", "selected", "reward",
)


# --- per-task table ---------------------------------------------------------

#: Per-task spec. ``dataset`` is the public Kaggle Dataset
#: (owner/slug) and ``file`` the CSV inside its zip; the
#: downloader normalizes that CSV to ``train.csv``. ``target`` /
#: ``id_column`` are columns of that CSV (``id_column: None``
#: means val rows are identified by row position). ``target_map``
#: encodes a string target to 0/1 at split time. ``reference``
#: names the deterministic reference predictor (see
#: _reference_predict); ``time_column`` forces a chronological
#: split for time series. All 12 datasets were downloaded and
#: header-checked 2026-12-27; none needs competition rules.
COMPETITION_SPECS = {
    "adult-census-income": {
        "dataset": "uciml/adult-census-income", "file": "adult.csv",
        "metric": "accuracy", "target": "income",
        "target_map": {"<=50K": 0, ">50K": 1},
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "majority",
        "reference_note": "Majority income class (<=50K encoded 0, "
        ">50K encoded 1).",
    },
    "heart-disease": {
        "dataset": "johnsmith88/heart-disease-dataset",
        "file": "heart.csv",
        "metric": "accuracy", "target": "target",
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "majority",
        "reference_note": "Majority heart-disease class.",
    },
    "telco-churn": {
        "dataset": "blastchar/telco-customer-churn",
        "file": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "metric": "roc_auc", "target": "Churn",
        "target_map": {"No": 0, "Yes": 1},
        "id_column": "customerID", "time_column": None,
        "split": "stratified", "reference": "constant_half",
        "reference_note": "Constant predicted probability 0.5, i.e. "
        "ROC AUC 0.5 by construction (Churn No encoded 0, Yes 1); "
        "predictions must be probabilities.",
    },
    "mushroom-classification": {
        "dataset": "uciml/mushroom-classification",
        "file": "mushrooms.csv",
        "metric": "accuracy", "target": "class",
        "target_map": {"e": 0, "p": 1},
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "majority",
        "reference_note": "Majority class (edible e encoded 0, "
        "poisonous p encoded 1).",
    },
    "california-housing": {
        "dataset": "camnugent/california-housing-prices",
        "file": "housing.csv",
        "metric": "rmsle", "target": "median_house_value",
        "id_column": None, "time_column": None,
        "split": "random", "reference": "median",
        "reference_note": "Median median_house_value of the local "
        "train part.",
    },
    "diamonds": {
        "dataset": "shivam2503/diamonds", "file": "diamonds.csv",
        "metric": "rmsle", "target": "price",
        "id_column": None, "time_column": None,
        "split": "random", "reference": "median",
        "reference_note": "Median price of the local train part. "
        "The first CSV column is an unnamed row index.",
    },
    "abalone": {
        "dataset": "rodolfomendes/abalone-dataset",
        "file": "abalone.csv",
        "metric": "rmse", "target": "Rings",
        "id_column": None, "time_column": None,
        "split": "random", "reference": "median",
        "reference_note": "Median Rings of the local train part.",
    },
    "wine-quality": {
        "dataset": "uciml/red-wine-quality-cortez-et-al-2009",
        "file": "winequality-red.csv",
        "metric": "rmse", "target": "quality",
        "id_column": None, "time_column": None,
        "split": "random", "reference": "median",
        "reference_note": "Median quality of the local train part.",
    },
    "sms-spam": {
        "dataset": "uciml/sms-spam-collection-dataset",
        "file": "spam.csv",
        "metric": "f1", "target": "v1",
        "target_map": {"ham": 0, "spam": 1},
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "keyword_rule",
        "reference_note": "Predict 1 (spam) when the message text "
        "(v2 column) contains any of a fixed spam-word list, "
        "else 0 (ham).",
    },
    "bike-sharing": {
        "dataset": "lakshmi25npathi/bike-sharing-dataset",
        "file": "hour.csv",
        "metric": "rmsle", "target": "cnt",
        "id_column": "instant", "time_column": "dteday",
        "split": "chronological", "reference": "median",
        "reference_note": "Median cnt of the local train part. "
        "Chronological split: last 20% of rows is val. The "
        "casual/registered columns sum to cnt; the reference "
        "ignores them.",
    },
    "mnist": {
        "dataset": "oddrationale/mnist-in-csv",
        "file": "mnist_train.csv",
        "metric": "accuracy", "target": "label",
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "majority",
        "reference_note": "Majority digit class (mnist_train.csv "
        "has no id column; val rows are identified by row "
        "position).",
    },
    "heart-failure": {
        "dataset": "fedesoriano/heart-failure-prediction",
        "file": "heart.csv",
        "metric": "accuracy", "target": "HeartDisease",
        "id_column": None, "time_column": None,
        "split": "stratified", "reference": "majority",
        "reference_note": "Majority HeartDisease class.",
    },
}


class DataUnavailableError(RuntimeError):
    """A benchmark task's data could not be downloaded or found."""


class LeakageError(ValueError):
    """A held-out benchmark task id appears in the training inputs."""


# --- metric implementations (pure stdlib) ---------------------------------


def _as_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def compute_metric(metric: str, y_true: list[float], y_pred: list[float]) -> float:
    """Score predictions with a canonical metric.

    ``y_true`` / ``y_pred`` are parallel lists. Accuracy and F1
    threshold predictions at 0.5 (predictions are class labels or
    probabilities); RMSLE clips both sides at 0 before log1p.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("metric needs non-empty, equal-length inputs")
    if metric == "accuracy":
        correct = sum(
            1 for y, p in zip(y_true, y_pred) if int(round(p)) == int(round(y))
        )
        return correct / len(y_true)
    if metric == "rmse":
        return math.sqrt(
            sum((y - p) ** 2 for y, p in zip(y_true, y_pred)) / len(y_true)
        )
    if metric == "rmsle":
        return math.sqrt(
            sum(
                (math.log1p(max(y, 0.0)) - math.log1p(max(p, 0.0))) ** 2
                for y, p in zip(y_true, y_pred)
            )
            / len(y_true)
        )
    if metric == "f1":
        tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p >= 0.5)
        fp = sum(1 for y, p in zip(y_true, y_pred) if y != 1 and p >= 0.5)
        fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p < 0.5)
        if tp == 0:
            return 0.0
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        return 2 * precision * recall / (precision + recall)
    if metric == "roc_auc":
        # Mann-Whitney rank AUC with average ranks for ties.
        order = sorted(range(len(y_true)), key=lambda i: y_pred[i])
        ranks = [0.0] * len(y_true)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and y_pred[order[j + 1]] == y_pred[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1  # 1-based average rank
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        n_pos = sum(1 for y in y_true if y == 1)
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("ROC AUC needs both classes in val")
        return (
            sum(r for y, r in zip(y_true, ranks) if y == 1)
            - n_pos * (n_pos + 1) / 2
        ) / (n_pos * n_neg)
    raise ValueError(f"unknown metric: {metric!r}")


def canonical_metric(metric: str) -> str:
    """Normalize a manifest metric string to a canonical metric key."""
    key = METRIC_ALIASES.get(str(metric).strip().lower())
    if key is None:
        raise ValueError(f"unknown metric: {metric!r}")
    return key


# --- code extraction --------------------------------------------------------


_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)?[ \t]*\n(.*?)\n?```", re.DOTALL | re.IGNORECASE
)
# A final fence the generation budget cut off before closing.
_OPEN_FENCE_RE = re.compile(
    r"```(?:python|py)?[ \t]*\n(.*)\Z", re.DOTALL | re.IGNORECASE
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_START_RE = re.compile(
    r"^(?:import\s|from\s+\S+\s+import\s|def\s|class\s|"
    r"if\s+__name__)"
)


def _compiles(code: str) -> bool:
    try:
        compile(code, "<generated>", "exec")
    except (SyntaxError, ValueError):
        return False
    return True


def _code_score(code: str) -> tuple:
    """Rank candidate code blocks: a real solution beats a fragment.

    The 2026-12-29 baseline run showed why first-fence wins is wrong:
    the thinking model spent its 4096-token budget reasoning, and the
    only fences in several outputs wrapped short fragments quoted
    inside that reasoning (adult-census-income extracted a 204-byte
    ``check_array`` snippet; heart-disease/abalone/wine-quality
    extracted partial functions that never wrote predictions.csv).
    Prefer compilable blocks that mention predictions.csv, then
    blocks with imports, then longer blocks.
    """
    return (
        _compiles(code),
        "predictions.csv" in code,
        bool(re.search(r"^\s*(?:import|from)\s", code, re.MULTILINE)),
        len(code),
    )


def extract_code(generated_text: str) -> str:
    """Extract Python code from generated text.

    Strips ``<think>`` reasoning, then picks the best fenced block
    (see :func:`_code_score`), including a final unclosed fence.
    Without any fence, accepts the whole text only when it compiles,
    else salvages the longest compilable suffix starting at a
    top-level code line. Raises ValueError when nothing compilable
    is present -- reasoning prose is never executed as code; the
    caller treats that as a generation failure and may retry.
    """
    if not generated_text or not generated_text.strip():
        raise ValueError("model generated no text")
    text = _THINK_BLOCK_RE.sub("", generated_text)
    # An unclosed <think> means the budget died mid-reasoning; only
    # text before it (rare) can hold a solution.
    unclosed = text.lower().find("<think>")
    if unclosed != -1:
        text = text[:unclosed]
    if not text.strip():
        raise ValueError("model generated only reasoning, no code")
    candidates = [m.group(1) for m in _CODE_FENCE_RE.finditer(text)]
    tail = _OPEN_FENCE_RE.search(text)
    if tail and tail.group(1).strip() not in [c.strip() for c in candidates]:
        candidates.append(tail.group(1))
    candidates = [c for c in candidates if c.strip()]
    if candidates:
        best = max(candidates, key=_code_score)
        if _compiles(best):
            return best.strip() + "\n"
        raise ValueError(
            "extracted code does not compile "
            f"({len(candidates)} fenced block(s), best {len(best)} chars)"
        )
    if _compiles(text):
        return text.strip() + "\n"
    lines = text.splitlines()
    salvaged = []
    for i, line in enumerate(lines):
        if _CODE_START_RE.match(line):
            suffix = "\n".join(lines[i:])
            if _compiles(suffix):
                salvaged.append(suffix)
    if salvaged:
        return max(salvaged, key=_code_score).strip() + "\n"
    raise ValueError(
        "no compilable Python code in generated text "
        f"({len(generated_text)} chars; likely reasoning prose or "
        "a truncated fragment)"
    )


#: Version of the on-disk split layout. Version 2 writes ``val.csv``
#: without the target column and keeps the true values in
#: :data:`VAL_LABELS_FILE`; version 3 (benchmark v2) additionally
#: encodes string targets to 0/1 via the spec's ``target_map``. A
#: cached split of any other version is rebuilt, so an old
#: ``val.csv`` that still holds the answers is never reused.
SPLIT_FORMAT = 3

#: Where the val answers live, relative to the task directory.
#: Deliberately NOT inside ``work/``, the directory generated code
#: runs in.
VAL_LABELS_FILE = Path("answers") / "val_labels.csv"


# --- external CSV encoding --------------------------------------------------


def _detect_csv_encoding(path: str | Path) -> str:
    """Encoding to read an external CSV with: UTF-8, else latin-1.

    Downloaded dataset CSVs are not all UTF-8: the sms-spam
    ``spam.csv`` is latin-1 (``\xa3`` etc.), and opening it as
    strict UTF-8 killed the split with a decode error
    (2026-12-28 baseline eval). Validate the whole file as
    UTF-8 (BOM tolerated) with an incremental decoder -- a
    prefix sample could miss a late invalid byte and fail
    mid-split after partial output -- and fall back to
    latin-1, which decodes any byte sequence and preserves
    the characters. Split outputs are always written UTF-8,
    so generated code and the scorer see one encoding.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8-sig"


# --- prompt -----------------------------------------------------------------


def build_prompt(
    competition_id: str,
    spec: dict,
    *,
    target_column: str,
    id_column: str | None,
    columns: list[str],
    column_types: dict[str, str],
    n_train_rows: int,
    n_val_rows: int,
    sample_rows: str,
    files: list[str],
) -> str:
    """Build the fixed deterministic prompt for one benchmark task.

    The prompt states the task, the files in the working directory,
    the schema, the target/id columns, the metric, and the exact
    output contract (read ``train_local.csv`` / ``val.csv`` from
    the working directory, write ``predictions.csv`` with columns
    ``id,prediction``). ``val.csv`` is described as it is written:
    without the target column. ``sample_rows`` must come from the
    local train part, never from val, so the prompt carries no val
    answers. It forbids network and Kaggle-API use and
    fixes seed 42. Nothing in the prompt depends on the model
    under test, so base and candidate runs get identical prompts
    for the same task.
    """
    prediction_kind = (
        "the predicted probability of class 1 (a number between 0 and 1)"
        if spec["metric"] == "roc_auc"
        else "the predicted value of the target column"
    )
    id_line = (
        f"ID column: {id_column}. The predictions file must use these IDs."
        if id_column
        else "There is no ID column: val rows are identified by their "
        "0-based row position in val.csv (0, 1, 2, ...); use that as id."
    )
    if len(columns) <= MAX_PROMPT_SCHEMA_COLUMNS:
        schema_lines = "\n".join(
            f"- {name}: {column_types.get(name, 'string')}"
            for name in columns
        )
    else:
        head = columns[:32]
        tail = columns[-8:]
        omitted = columns[len(head):-len(tail)]
        omitted_types: dict[str, int] = {}
        for name in omitted:
            kind = column_types.get(name, "string")
            omitted_types[kind] = omitted_types.get(kind, 0) + 1
        type_summary = ", ".join(
            f"{count} {kind}" for kind, count in sorted(omitted_types.items())
        )
        schema_lines = "\n".join(
            [f"- {name}: {column_types.get(name, 'string')}" for name in head]
            + [
                f"- ... {len(omitted)} more columns omitted from this "
                f"prompt ({type_summary}); read the full header from "
                f"train_local.csv ..."
            ]
            + [f"- {name}: {column_types.get(name, 'string')}" for name in tail]
        )
    return (
        f"You are solving the held-out benchmark task "
        f"'{competition_id}' "
        f"({spec.get('task_type', 'tabular')} task, metric: "
        f"{spec['metric']}).\n\n"
        f"Files in your working directory:\n"
        + "".join(f"- {name}\n" for name in files)
        + f"\n- train_local.csv: {n_train_rows} training rows "
        f"(the local train split; fit only on this file).\n"
        f"- val.csv: {n_val_rows} validation rows WITHOUT the "
        f"{target_column} column. Predict the target for these rows; "
        f"the true values are held back and used only to score your "
        f"predictions.\n\n"
        f"Schema of train_local.csv (val.csv has the same columns "
        f"except {target_column}):\n{schema_lines}\n\n"
        f"Target column: {target_column}. {id_line}\n\n"
        f"Sample rows of train_local.csv (truncated):\n{sample_rows}\n\n"
        f"Write a complete, runnable Python solution. Rules:\n"
        f"- Read train_local.csv and val.csv from the working "
        f"directory (relative paths only).\n"
        f"- Write predictions.csv in the working directory with "
        f"exactly two columns: id,prediction, one row per val row, "
        f"in val.csv order. prediction is {prediction_kind}.\n"
        f"- Use only the Python standard library, pandas, numpy, "
        f"and scikit-learn. Set random_state=42 / seed 42 everywhere.\n"
        f"- Do NOT use the internet, the Kaggle API, or any "
        f"credentials. Do NOT read any file outside the working "
        f"directory. Fit only on train_local.csv; val.csv holds no "
        f"target values and they must not be obtained any other way.\n"
        f"- The code must run with `python solution.py` and finish "
        f"quickly on the data given.\n"
        f"- Output a COMPLETE program: every name you use must be "
        f"imported or defined in the code; no placeholders, no "
        f"ellipsis, no fragments. The program must actually write "
        f"predictions.csv before it exits. Keep it under about 200 "
        f"lines; a short working solution beats a long unfinished "
        f"one.\n\n"
        f"Do not reason or explain in your reply. Reply with only "
        f"the Python code in a single ```python fenced block, "
        f"nothing else."
    )


def _without(values: list[str], index: int) -> list[str]:
    """``values`` with the item at ``index`` left out."""
    return values[:index] + values[index + 1:]


# --- data access ------------------------------------------------------------


def default_downloader(competition_id: str, dest_dir: Path) -> Path:
    """Download a benchmark task's public dataset into *dest_dir*.

    Benchmark v2 tasks are public Kaggle Datasets, not
    competitions: no rules acceptance, no leaderboard. Runs
    ``kaggle datasets download -d <owner/slug> -p dest --unzip``
    (auth via ``scripts/kaggle_auth.py``; ``KAGGLE_TOKEN`` from
    the environment, never printed), then copies the spec's CSV
    to ``train.csv`` in *dest_dir*, the layout the rest of the
    solver expects. Raises :class:`DataUnavailableError` on any
    failure, including an unknown task id.
    """
    spec = COMPETITION_SPECS.get(str(competition_id))
    if spec is None:
        raise DataUnavailableError(
            f"no benchmark spec for task {competition_id!r}"
        )
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        import sys as _sys

        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
        from kaggle_auth import configure_kaggle_auth  # noqa: PLC0415

        configure_kaggle_auth()
    except Exception as exc:  # noqa: BLE001 - auth failure is a data failure
        raise DataUnavailableError(
            f"could not configure Kaggle auth for {competition_id}: {exc}"
        ) from exc
    try:
        completed = subprocess.run(
            ["kaggle", "datasets", "download", "-d", spec["dataset"],
             "-p", str(dest_dir), "--unzip", "--force"],
            capture_output=True, text=True, timeout=1800, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DataUnavailableError(
            f"kaggle download failed for {competition_id}: {exc}"
        ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise DataUnavailableError(
            f"kaggle download failed for {competition_id} "
            f"(exit {completed.returncode}): {detail[:500]}"
        )
    source = dest_dir / spec["file"]
    if not source.is_file():
        # Some datasets nest files in a subdirectory of the zip.
        matches = sorted(dest_dir.rglob(spec["file"]))
        if not matches:
            raise DataUnavailableError(
                f"dataset {spec['dataset']} for {competition_id} "
                f"contains no {spec['file']}"
            )
        source = matches[0]
    train_csv = dest_dir / "train.csv"
    if source.resolve() != train_csv.resolve():
        shutil.copyfile(source, train_csv)
    return dest_dir


def find_train_file(data_dir: Path) -> Path:
    """Locate the task train file inside a downloaded data dir."""
    data_dir = Path(data_dir)
    direct = data_dir / "train.csv"
    if direct.is_file():
        return direct
    # Files the solver wrote itself (the split in work/, the val
    # labels in answers/) are never the task's train file.
    own = (data_dir / "work", data_dir / VAL_LABELS_FILE.parent)

    def _downloaded(pattern: str) -> list[Path]:
        return sorted(
            path for path in data_dir.rglob(pattern)
            if not any(folder in path.parents for folder in own)
        )

    candidates = _downloaded("train*.csv")
    if candidates:
        return candidates[0]
    csvs = _downloaded("*.csv")
    if csvs:
        return csvs[0]
    raise DataUnavailableError(f"no CSV file found in {data_dir}")


def _is_val_row(seed: int, strat_key: str, row_index: int, val_fraction: float) -> bool:
    """Deterministic hash-based val assignment (seed, key, index)."""
    digest = hashlib.sha256(
        f"{seed}:{strat_key}:{row_index}".encode("utf-8")
    ).hexdigest()
    return (int(digest[:8], 16) % 10000) < int(val_fraction * 10000)


def _infer_type(values: list[str]) -> str:
    """Infer a column type from sample string values."""
    non_empty = [v for v in values if v not in ("", None)]
    if not non_empty:
        return "string"
    try:
        for v in non_empty:
            int(v)
        return "int"
    except ValueError:
        pass
    try:
        for v in non_empty:
            float(v)
        return "float"
    except ValueError:
        pass
    return "string"


# --- reference predictors ---------------------------------------------------


def _reference_predict(
    reference: str,
    *,
    train_targets: list[float],
    val_rows: list[list[str]],
    header: list[str],
    target_idx: int,
) -> list[float]:
    """Deterministic reference predictions for the val rows.

    ``train_targets`` are the local-train targets (for
    median/majority fitting); ``val_rows`` are the val rows as
    value lists aligned with ``header``. Never uses the model.
    """
    if reference == "median":
        if not train_targets:
            raise ValueError("median reference needs train targets")
        value = statistics.median(train_targets)
        return [value] * len(val_rows)
    if reference == "majority":
        if not train_targets:
            raise ValueError("majority reference needs train targets")
        counts: dict[float, int] = {}
        for target in train_targets:
            counts[target] = counts.get(target, 0) + 1
        value = max(sorted(counts), key=lambda k: counts[k])
        return [value] * len(val_rows)
    if reference == "constant_half":
        return [0.5] * len(val_rows)
    if reference == "keyword_rule":
        text_idx = None
        for name in ("v2", "text", "tweet", "excerpt"):
            if name in header:
                text_idx = header.index(name)
                break
        if text_idx is None:
            # Fall back to the longest string column of the first row.
            text_idx = 0
        predictions = []
        for row in val_rows:
            text = str(row[text_idx]).lower() if text_idx < len(row) else ""
            predictions.append(
                1.0 if any(word in text for word in SPAM_KEYWORDS) else 0.0
            )
        return predictions
    raise ValueError(f"unknown reference: {reference!r}")


# --- generation interface ---------------------------------------------------


class ModelGenerator:
    """Greedy text generation wrapping a loaded model + tokenizer.

    Deterministic: ``do_sample=False``, fixed seed, fixed
    ``max_new_tokens``. Heavy imports (torch) happen only when
    generating, so importing this module never needs the GPU stack.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        seed: int = SEED,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.seed = seed

    def __call__(self, prompt: str) -> str:
        import torch  # noqa: PLC0415 - lazy: GPU stack only in-kernel

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        messages = [{"role": "user", "content": prompt}]
        # The base model is a thinking model: with the chat
        # template's default it spends the whole max_new_tokens
        # budget reasoning and never reaches the code fence
        # (2026-12-29 baseline: 7/12 outputs were pure reasoning
        # prose truncated mid-thought). Disable thinking so the
        # budget goes to the solution. Templates that do not know
        # the kwarg raise TypeError; fall back to the default.
        try:
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            )
        except TypeError:
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        device = next(self.model.parameters()).device
        # The training loader sets model.config.use_cache=False
        # (gradient checkpointing); generation must not inherit
        # it. Without a KV cache every decode step re-runs the
        # full prompt+generated sequence and materializes
        # logits for every position ([1, seq_len, 248320]) --
        # the mnist prompt OOMed a T4 that way (2026-12-28).
        # use_cache=True keeps decode to one position per step.
        # empty_cache around the call returns the previous
        # task's fragmented blocks before this task allocates.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            if hasattr(inputs, "items") and "input_ids" in inputs:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                prompt_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        do_sample=False,
                        use_cache=True,
                        max_new_tokens=self.max_new_tokens,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
            else:
                inputs = inputs.to(device)
                prompt_len = inputs.shape[1]
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs,
                        do_sample=False,
                        use_cache=True,
                        max_new_tokens=self.max_new_tokens,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
            generated = outputs[0][prompt_len:]
            return self.tokenizer.decode(
                generated, skip_special_tokens=True
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def load_model_for_eval(model_ref: str, config: dict):
    """Load the pinned base model, plus a LoRA adapter when asked.

    ``model_ref`` is ``"base"`` or an adapter directory. Adapters
    are applied with PEFT on top of the pinned base (adapters
    first; a merged model is used only when one is supplied as a
    full model directory -- this loader does not merge).
    Returns ``(model, tokenizer)``.
    """
    from src.training.model_loader import (  # noqa: PLC0415 - lazy
        load_base_model,
        load_tokenizer,
    )

    model = load_base_model(config)
    # load_base_model disables the KV cache for training;
    # evaluation only generates, so turn it back on (see
    # ModelGenerator: cacheless decode OOMed on mnist).
    model.config.use_cache = True
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.use_cache = True
    if model_ref != "base":
        from peft import PeftModel  # noqa: PLC0415 - lazy

        model = PeftModel.from_pretrained(model, str(model_ref))
    tokenizer = load_tokenizer(config)
    return model, tokenizer


# --- leakage guard ------------------------------------------------------------


def check_training_leakage(
    train_file: str | Path | None,
    held_out_ids: list[str],
) -> dict:
    """Refuse when any held-out id appears in the training inputs.

    Returns the leakage report. Raises :class:`LeakageError` on
    overlap. A missing training file means there is nothing to
    check in-kernel (packaging copies it in); it is not treated
    as leakage, but the report records ``train_file_missing``.
    """
    if train_file is None or not Path(train_file).is_file():
        return {
            "train_count": 0,
            "eval_count": len(held_out_ids),
            "overlap_count": 0,
            "overlap_ids": [],
            "clean": True,
            "train_file_missing": True,
        }
    train_ids = []
    with Path(train_file).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("competition_id"):
                train_ids.append(str(record["competition_id"]))
    report = detect_leakage(train_ids, held_out_ids)
    if not report["clean"]:
        raise LeakageError(
            "held-out competition(s) in training inputs: "
            + ", ".join(report["overlap_ids"])
            + "; refusing to evaluate a contaminated benchmark"
        )
    return report


def _repair_prompt(prompt: str, failure: str, code: str | None) -> str:
    """Follow-up prompt after a failed attempt at one task."""
    previous = ""
    if code:
        previous = (
            "\n\nYour previous attempt was:\n```python\n"
            + code[:6000]
            + "\n```"
        )
    return (
        prompt
        + "\n\nYour previous attempt failed: "
        + failure
        + previous
        + "\n\nWrite a corrected COMPLETE program. Import every "
        "name you use, define everything you call, and make sure "
        "the program writes predictions.csv (id,prediction) in the "
        "working directory before exiting. Keep it short and "
        "simple. Do not reason or explain. Reply with only the "
        "Python code in a single ```python fenced block, nothing "
        "else."
    )


# --- the solver -----------------------------------------------------------------


class CompetitionSolver:
    """Solve one held-out competition per call; see module docstring.

    ``generate`` is a callable ``generate(prompt) -> str`` (a
    :class:`ModelGenerator` in-kernel, a mock in tests).
    ``data_root`` holds one downloaded competition per
    sub-directory plus a ``work`` area per competition.
    """

    def __init__(
        self,
        generate,
        *,
        data_root: str | Path,
        seed: int = SEED,
        val_fraction: float = VAL_FRACTION,
        max_new_tokens: int = MAX_NEW_TOKENS,
        execution_timeout_s: int = EXECUTION_TIMEOUT_S,
        execution_memory_mb: int = EXECUTION_MEMORY_MB,
        downloader=None,
        executor_factory=None,
    ) -> None:
        self.generate = generate
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.val_fraction = val_fraction
        self.max_new_tokens = max_new_tokens
        self.execution_timeout_s = execution_timeout_s
        self.execution_memory_mb = execution_memory_mb
        self.downloader = downloader or default_downloader
        self.executor_factory = executor_factory or (
            lambda sandbox_dir: Executor(
                sandbox_dir,
                default_timeout_s=execution_timeout_s,
                default_memory_mb=execution_memory_mb,
            )
        )

    # -- data preparation -------------------------------------------------

    def _prepare_split(self, competition_id: str, spec: dict) -> dict:
        """Download (if needed) and split the train file.

        Returns a dict with the work dir, header, target/id
        columns, row counts, val rows (lists aligned with the
        header), and schema info. The split files are written
        once per competition and reused on repeat calls.

        Generated code runs in ``work/`` and must not be handed
        the answers, so ``work/val.csv`` is written WITHOUT the
        target column. The true values go to
        :data:`VAL_LABELS_FILE` beside ``work/`` and are read back
        only here; the returned ``val_rows`` are the full rows
        (target included) and live in the scorer's memory only.
        """
        comp_dir = self.data_root / competition_id
        train_file = comp_dir / "train.csv"
        if not train_file.is_file():
            self.downloader(competition_id, comp_dir)
            train_file = find_train_file(comp_dir)
            if train_file.name != "train.csv":
                # Normalize the layout the rest of the solver expects.
                train_file.rename(comp_dir / "train.csv")
                train_file = comp_dir / "train.csv"
        work_dir = comp_dir / "work"
        train_local = work_dir / "train_local.csv"
        val_file = work_dir / "val.csv"
        meta_file = work_dir / "split_meta.json"
        labels_file = comp_dir / VAL_LABELS_FILE
        if (
            train_local.is_file() and val_file.is_file()
            and meta_file.is_file() and labels_file.is_file()
        ):
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("split_format") == SPLIT_FORMAT:
                val_rows = self._read_val_rows(
                    val_file, labels_file, meta["target_idx"]
                )
                if val_rows is not None:
                    return {**meta, "work_dir": work_dir, "val_rows": val_rows}
        # No usable cached split (none yet, one written in the old
        # layout where val.csv still held the target, or one whose
        # files no longer agree): build it anew.

        work_dir.mkdir(parents=True, exist_ok=True)
        labels_file.parent.mkdir(parents=True, exist_ok=True)
        with train_file.open(
            "r", encoding=_detect_csv_encoding(train_file), newline=""
        ) as handle:
            reader = csv.reader(handle)
            header = next(reader)
            if spec.get("target") and spec["target"] in header:
                target_column, target_detected = spec["target"], False
            else:
                target_column, target_detected = header[-1], True
            if spec.get("id_column") and spec["id_column"] in header:
                id_column = spec["id_column"]
            elif "id" in [c.lower() for c in header]:
                id_column = header[[c.lower() for c in header].index("id")]
            else:
                id_column = None
            target_idx = header.index(target_column)
            id_idx = header.index(id_column) if id_column else None
            time_idx = None
            if spec.get("time_column") and spec["time_column"] in header:
                time_idx = header.index(spec["time_column"])

            # First pass (chronological only): count rows.
            total_rows = 0
            if spec["split"] == "chronological":
                for _ in reader:
                    total_rows += 1
                train_cutoff = int(total_rows * (1 - self.val_fraction))
                handle.seek(0)
                next(reader)  # skip header again
            sample: dict[str, list[str]] = {name: [] for name in header}
            train_targets: list[float] = []
            val_rows: list[list[str]] = []
            sample_train_rows: list[list[str]] = []
            with train_local.open("w", encoding="utf-8", newline="") as train_out, \
                    val_file.open("w", encoding="utf-8", newline="") as val_out, \
                    labels_file.open("w", encoding="utf-8", newline="") as labels_out:
                train_writer = csv.writer(train_out)
                val_writer = csv.writer(val_out)
                labels_writer = csv.writer(labels_out)
                train_writer.writerow(header)
                # val.csv: every column except the target.
                val_writer.writerow(_without(header, target_idx))
                labels_writer.writerow(["row", target_column])
                n_train = 0
                target_map = spec.get("target_map") or {}
                for row_index, row in enumerate(reader):
                    if len(row) < len(header):
                        row = row + [""] * (len(header) - len(row))
                    row = row[: len(header)]
                    if target_map:
                        # String target (income, Churn, class, v1):
                        # encode to 0/1 everywhere the row is
                        # written or scored. An unmapped value is
                        # left as-is and fails scoring honestly.
                        mapped = target_map.get(row[target_idx].strip())
                        if mapped is not None:
                            row[target_idx] = str(mapped)
                    if spec["split"] == "chronological":
                        is_val = row_index >= train_cutoff
                    elif spec["split"] == "stratified":
                        is_val = _is_val_row(
                            self.seed, row[target_idx], row_index,
                            self.val_fraction,
                        )
                    else:
                        is_val = _is_val_row(
                            self.seed, "", row_index, self.val_fraction,
                        )
                    for name, value in zip(header, row):
                        if len(sample[name]) < 50:
                            sample[name].append(value)
                    if is_val:
                        val_writer.writerow(_without(row, target_idx))
                        labels_writer.writerow([len(val_rows), row[target_idx]])
                        val_rows.append(row)
                    else:
                        train_writer.writerow(row)
                        if len(sample_train_rows) < 3:
                            sample_train_rows.append(row)
                        target = _as_float(row[target_idx])
                        if target is not None:
                            train_targets.append(target)
                        n_train += 1
        column_types = {
            name: _infer_type(values) for name, values in sample.items()
        }
        # The sample shown in the prompt comes from the local train
        # part: val rows carry answers the model must not be shown.
        sample_text = "".join(
            ",".join(row) + "\n" for row in sample_train_rows
        )[:PROMPT_SAMPLE_CHARS]
        meta = {
            "split_format": SPLIT_FORMAT,
            "competition_id": competition_id,
            "header": header,
            "target_column": target_column,
            "target_detected": target_detected,
            "id_column": id_column,
            "target_idx": target_idx,
            "id_idx": id_idx,
            "time_idx": time_idx,
            "column_types": column_types,
            "n_train_rows": n_train,
            "n_val_rows": len(val_rows),
            "sample_rows": sample_text,
            "train_targets": train_targets,
        }
        # train_targets can be large (mnist); keep them out of
        # the cached meta file and recompute from train_local when
        # reusing a cached split.
        meta_to_store = {k: v for k, v in meta.items() if k != "train_targets"}
        meta_file.write_text(json.dumps(meta_to_store), encoding="utf-8")
        return {**meta, "work_dir": work_dir, "val_rows": val_rows}

    @staticmethod
    def _read_rows(path: Path) -> list[list[str]]:
        with Path(path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader)
            return [row for row in reader if row]

    @classmethod
    def _read_val_rows(
        cls, val_file: Path, labels_file: Path, target_idx: int
    ) -> list[list[str]] | None:
        """Rebuild the full val rows of a cached split, in memory.

        ``val.csv`` has no target column; the target of each row is
        put back at ``target_idx`` from the labels file, so the rows
        line up with the header again for the scorer and the
        reference predictor. Returns None when the two files do not
        hold the same number of rows (the caller then rebuilds).
        """
        rows = cls._read_rows(val_file)
        labels = [
            row[1] if len(row) > 1 else ""
            for row in cls._read_rows(labels_file)
        ]
        if len(rows) != len(labels):
            return None
        return [
            row[:target_idx] + [label] + row[target_idx:]
            for row, label in zip(rows, labels)
        ]

    def _train_targets(self, work_dir: Path, target_idx: int) -> list[float]:
        targets: list[float] = []
        with (work_dir / "train_local.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                value = _as_float(row[target_idx]) if target_idx < len(row) else None
                if value is not None:
                    targets.append(value)
        return targets

    # -- scoring ------------------------------------------------------------

    def _score_predictions(
        self,
        spec: dict,
        meta: dict,
        predictions_path: Path,
    ) -> tuple[float, bool, bool]:
        """Validate predictions.csv and score it.

        Returns ``(score, submission_valid, clipped)``. Raises
        ValueError when the submission is invalid (wrong rows,
        unknown ids, non-numeric values).
        """
        header = meta["header"]
        target_idx = meta["target_idx"]
        id_idx = meta["id_idx"]
        val_rows = meta["val_rows"]
        expected_ids = [
            (row[id_idx] if id_idx is not None else str(i))
            for i, row in enumerate(val_rows)
        ]
        predictions: dict[str, float] = {}
        with predictions_path.open(
            "r", encoding=_detect_csv_encoding(predictions_path), newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "id" not in [
                (name or "").strip().lower() for name in reader.fieldnames
            ] or "prediction" not in [
                (name or "").strip().lower() for name in reader.fieldnames
            ]:
                raise ValueError(
                    "predictions.csv must have id,prediction columns"
                )
            id_key = next(
                name for name in reader.fieldnames
                if (name or "").strip().lower() == "id"
            )
            pred_key = next(
                name for name in reader.fieldnames
                if (name or "").strip().lower() == "prediction"
            )
            for row in reader:
                raw_id = str(row[id_key]).strip()
                value = _as_float(row[pred_key])
                if value is None:
                    raise ValueError(
                        f"non-numeric prediction for id {raw_id!r}"
                    )
                if raw_id in predictions:
                    raise ValueError(f"duplicate prediction for id {raw_id!r}")
                predictions[raw_id] = value
        if len(predictions) != len(expected_ids):
            raise ValueError(
                f"predictions.csv has {len(predictions)} rows, "
                f"expected {len(expected_ids)}"
            )
        missing = [i for i in expected_ids if i not in predictions]
        if missing:
            raise ValueError(
                f"predictions.csv missing {len(missing)} val ids "
                f"(e.g. {missing[0]!r})"
            )
        y_true = [
            _as_float(row[target_idx]) for row in val_rows
        ]
        if any(v is None for v in y_true):
            raise ValueError("val targets contain non-numeric values")
        y_pred = [predictions[i] for i in expected_ids]
        clipped = False
        if spec["metric"] == "rmsle" and any(p < 0 for p in y_pred):
            y_pred = [max(p, 0.0) for p in y_pred]
            clipped = True
        if spec["metric"] == "roc_auc":
            if any(p < 0 or p > 1 for p in y_pred):
                y_pred = [min(max(p, 0.0), 1.0) for p in y_pred]
                clipped = True
        score = compute_metric(spec["metric"], y_true, y_pred)
        return score, True, clipped

    # -- main entry point ---------------------------------------------------

    def __call__(self, competition: dict) -> dict:
        """Solve one competition; returns the benchmark result dict."""
        competition_id = competition.get("competition_id") or competition.get("id")
        spec = COMPETITION_SPECS.get(str(competition_id)) if competition_id else None
        if spec is None:
            return {
                "status": "error",
                "score": None,
                "normalized_score": None,
                "submission_valid": None,
                "error": f"no solver spec for benchmark task {competition_id!r}",
            }
        try:
            metric = canonical_metric(
                competition.get("metric") or spec["metric"]
            )
        except ValueError as exc:
            return {
                "status": "error", "score": None, "normalized_score": None,
                "submission_valid": None, "error": str(exc),
            }
        spec = {**spec, "metric": metric, "task_type": competition.get("task_type")}
        try:
            meta = self._prepare_split(str(competition_id), spec)
        except DataUnavailableError as exc:
            return {
                "status": "not_run",
                "score": None,
                "normalized_score": None,
                "submission_valid": None,
                "baseline_score": None,
                "metric_direction": METRIC_DIRECTIONS[metric],
                "error": str(exc),
            }
        except Exception as exc:  # noqa: BLE001 - one bad task must not kill the run
            return {
                "status": "error",
                "score": None,
                "normalized_score": None,
                "submission_valid": None,
                "error": f"split failed for {competition_id}: {exc}",
            }

        # Reference baseline on the same val split (no model involved).
        try:
            train_targets = meta.get("train_targets")
            if train_targets is None:
                train_targets = self._train_targets(
                    meta["work_dir"], meta["target_idx"]
                )
            reference_preds = _reference_predict(
                spec["reference"],
                train_targets=train_targets,
                val_rows=meta["val_rows"],
                header=meta["header"],
                target_idx=meta["target_idx"],
            )
            y_true = [
                _as_float(row[meta["target_idx"]]) for row in meta["val_rows"]
            ]
            reference_score = compute_metric(metric, y_true, reference_preds)
        except Exception as exc:  # noqa: BLE001 - reference failure is unmeasured
            return {
                "status": "error",
                "score": None,
                "normalized_score": None,
                "submission_valid": None,
                "error": f"reference baseline failed for {competition_id}: {exc}",
            }

        direction = METRIC_DIRECTIONS[metric]
        work_dir: Path = meta["work_dir"]
        # Generated code runs with cwd=work_dir and is told to read
        # nothing outside it, so the listing names only the two split
        # files that are really there. The raw download one level up
        # (the dataset CSVs, ...) is not in the working directory
        # and it holds the val answers, so it is not listed.
        files = ["train_local.csv", "val.csv"]
        prompt = build_prompt(
            str(competition_id),
            spec,
            target_column=meta["target_column"],
            id_column=meta["id_column"],
            columns=meta["header"],
            column_types=meta["column_types"],
            n_train_rows=meta["n_train_rows"],
            n_val_rows=meta["n_val_rows"],
            sample_rows=meta["sample_rows"],
            files=files,
        )
        # Generate, extract, execute -- with ONE automatic repair
        # retry. A single greedy generation that reasons instead of
        # coding, emits a fragment, crashes on a missing import, or
        # never writes predictions.csv used to zero the task
        # (10/12 in the 2026-12-29 baseline). The retry feeds the
        # exact failure back and re-asks for a complete program.
        # Timeouts are not retried: re-running a slow solution
        # would burn the execution budget twice.
        predictions_path = work_dir / "predictions.csv"
        attempt_prompt = prompt
        failure = None
        for attempt in range(2):
            if predictions_path.is_file():
                predictions_path.unlink()
            try:
                generated_text = self.generate(attempt_prompt)
                code = extract_code(generated_text)
            except Exception as exc:  # noqa: BLE001 - unmeasured, retry once
                failure = f"generation failed for {competition_id}: {exc}"
                attempt_prompt = _repair_prompt(prompt, failure, None)
                continue
            executor = self.executor_factory(work_dir)
            result = executor.run_code(code)
            if result.timed_out:
                return {
                    "status": "error",
                    "score": None,
                    "normalized_score": None,
                    "submission_valid": None,
                    "baseline_score": reference_score,
                    "metric_direction": direction,
                    "error": (
                        f"solution for {competition_id} timed out after "
                        f"{self.execution_timeout_s}s"
                    ),
                }
            if not result.succeeded:
                failure = (
                    f"solution for {competition_id} exited with code "
                    f"{result.returncode}: "
                    f"{(result.stderr or '').strip()[:500]}"
                )
                attempt_prompt = _repair_prompt(prompt, failure, code)
                continue
            if not predictions_path.is_file():
                failure = (
                    f"solution for {competition_id} wrote no "
                    "predictions.csv"
                )
                attempt_prompt = _repair_prompt(prompt, failure, code)
                continue
            failure = None
            break
        if failure is not None:
            return {
                "status": "error",
                "score": None,
                "normalized_score": None,
                "submission_valid": False,
                "baseline_score": reference_score,
                "metric_direction": direction,
                "error": failure + " (after one repair retry)",
            }
        try:
            score, valid, clipped = self._score_predictions(
                spec, meta, predictions_path
            )
        except Exception as exc:  # noqa: BLE001 - invalid submission is unmeasured
            return {
                "status": "error",
                "score": None,
                "normalized_score": None,
                "submission_valid": False,
                "baseline_score": reference_score,
                "metric_direction": direction,
                "error": f"invalid submission for {competition_id}: {exc}",
            }
        return {
            "status": "run",
            "score": score,
            "normalized_score": _normalized_score(score, reference_score, direction),
            "submission_valid": valid,
            "baseline_score": reference_score,
            "metric_direction": direction,
            "reference_method": spec["reference"],
            "reference_note": spec.get("reference_note"),
            "target_column": meta["target_column"],
            "target_detected": meta["target_detected"],
            "id_column": meta["id_column"],
            "val_rows": meta["n_val_rows"],
            "train_rows": meta["n_train_rows"],
            "fold_scores": [score],
            "predictions_clipped": clipped,
        }


def build_solver(
    model_ref: str,
    *,
    config: dict,
    data_root: str | Path,
    train_file: str | Path | None = None,
    held_out_ids: list[str] | None = None,
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
    max_new_tokens: int = MAX_NEW_TOKENS,
    execution_timeout_s: int = EXECUTION_TIMEOUT_S,
    execution_memory_mb: int = EXECUTION_MEMORY_MB,
) -> CompetitionSolver:
    """Build a solver around the loaded model.

    Loads the pinned base model (plus the LoRA adapter when
    ``model_ref`` names one), wraps it in a :class:`ModelGenerator`,
    and runs the leakage guard against ``train_file`` first --
    a contaminated training file refuses before any model is
    loaded or any benchmark task is attempted.
    """
    held_out = list(held_out_ids or [])
    if train_file is not None:
        check_training_leakage(train_file, held_out)
    model, tokenizer = load_model_for_eval(model_ref, config)
    generate = ModelGenerator(
        model, tokenizer, max_new_tokens=max_new_tokens, seed=seed
    )
    return CompetitionSolver(
        generate,
        data_root=data_root,
        seed=seed,
        val_fraction=val_fraction,
        max_new_tokens=max_new_tokens,
        execution_timeout_s=execution_timeout_s,
        execution_memory_mb=execution_memory_mb,
    )
