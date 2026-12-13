"""Solution scripts for the weekly synthetic training rows.

Each function here writes the *text* of a complete solution for one
task, obeying the exact contract the benchmark solver gives the model
(``src.evaluation.solver.build_prompt``): read ``train_local.csv`` and
``val.csv`` (which has no target column) from the working directory,
fit only on the train split,
write ``predictions.csv`` with ``id,prediction``, use only the standard
library, pandas, numpy and scikit-learn, seed 42.

Six strategies are available, one per kind of work the dataset
categories describe:

==============  ============================  =============================
strategy        what the script does          dataset category
==============  ============================  =============================
``linear``      regularised linear baseline   submission_workflows
``forest``      tree ensemble, one-hot        feature_engineering_modeling
``boost``       gradient boosting + features  feature_engineering_modeling
``cv_select``   cross-validated model choice  validation_statistics
``search``      small holdout grid search     experiment_optimization
``blend``       linear + boosting blend       ensembling_postprocessing
==============  ============================  =============================

This module never runs the code it writes. Whether a script works, and
how well, is measured by ``src.data.weekly_rows`` in the sandbox; a
script that fails or does not beat the trivial reference is not kept.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

STRATEGIES = ("linear", "forest", "boost", "cv_select", "search", "blend")

STRATEGY_CATEGORY = {
    "linear": "submission_workflows",
    "forest": "feature_engineering_modeling",
    "boost": "feature_engineering_modeling",
    "cv_select": "validation_statistics",
    "search": "experiment_optimization",
    "blend": "ensembling_postprocessing",
}

#: Top-level modules a generated solution may import.
ALLOWED_IMPORT_ROOTS = ("numpy", "pandas", "sklearn")

DATE_PARTS = ("month", "day_of_week", "day_of_year")

_SCORING = {
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "f1": "f1",
    "rmse": "neg_root_mean_squared_error",
    "rmsle": "neg_root_mean_squared_error",
}

_METRIC_SENTENCE = {
    "roc_auc": "ROC AUC scores a ranking, so the prediction column holds the "
    "class-1 probability.",
    "accuracy": "Accuracy is scored on hard labels, so the prediction column "
    "holds the predicted class.",
    "f1": "F1 is scored on the positive class, so the prediction column holds "
    "the predicted 0/1 label.",
    "rmse": "RMSE is scored on the raw target, so the model predicts it directly.",
    "rmsle": "RMSLE compares log1p values, so the model is fit on log1p of the "
    "target and predictions are mapped back with expm1 and clipped at zero.",
}


@dataclass(frozen=True)
class TaskView:
    """What a solution needs to know about a task (all from the prompt)."""

    target: str
    kind: str  # binary | multiclass | regression | positive
    metric: str  # roc_auc | accuracy | f1 | rmse | rmsle
    id_column: str | None
    date_column: str | None
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def is_classification(self) -> bool:
        return self.kind in ("binary", "multiclass")


@dataclass(frozen=True)
class Solution:
    strategy: str
    category: str
    code: str
    reasoning_summary: str


def _py(value) -> str:
    """Python literal for a string / list of strings."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_py(item) for item in value) + "]"
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _linear_estimator(task: TaskView, params: dict) -> str:
    if task.is_classification:
        return f"LogisticRegression(C={params['C']}, max_iter=2000, random_state=SEED)"
    return f"Ridge(alpha={params['alpha']}, random_state=SEED)"


def _forest_estimator(task: TaskView, params: dict, extra: str = "") -> str:
    name = params["forest"] + ("Classifier" if task.is_classification else "Regressor")
    body = extra or (
        f"n_estimators={params['n_estimators']}, "
        f"min_samples_leaf={params['min_samples_leaf']}"
    )
    return f"{name}({body}, random_state=SEED)"


def _boost_estimator(task: TaskView, params: dict, extra: str = "") -> str:
    name = "HistGradientBoosting" + (
        "Classifier" if task.is_classification else "Regressor"
    )
    body = extra or (
        f"max_iter={params['max_iter']}, learning_rate={params['learning_rate']}, "
        f"max_depth={params['max_depth']}, l2_regularization={params['l2']}"
    )
    return f"{name}({body}, random_state=SEED)"


_LINEAR_PREP = """ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])"""

_FOREST_PREP = """ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])"""

_BOOST_PREP = """ColumnTransformer([
    ("num", "passthrough", NUMERIC),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
])"""


def _indent(text: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line else line for line in text.splitlines())


def _predict_expr(task: TaskView, model: str, frame: str) -> str:
    if task.metric == "roc_auc":
        return f"{model}.predict_proba({frame})[:, 1]"
    if task.metric == "rmsle":
        return f"np.clip(np.expm1({model}.predict({frame})), 0, None)"
    return f"{model}.predict({frame})"


def _imports(strategy: str, task: TaskView, params: dict) -> list[str]:
    lines = ["from sklearn.compose import ColumnTransformer"]
    uses_linear = strategy in ("linear", "cv_select", "blend")
    uses_forest = strategy == "forest" or (
        strategy == "search" and params["search_model"] == "forest"
    )
    uses_boost = strategy in ("boost", "cv_select", "blend") or (
        strategy == "search" and params["search_model"] == "boost"
    )
    ensemble = []
    if uses_forest:
        ensemble.append(
            params["forest"] + ("Classifier" if task.is_classification else "Regressor")
        )
    if uses_boost:
        ensemble.append(
            "HistGradientBoosting"
            + ("Classifier" if task.is_classification else "Regressor")
        )
    if ensemble:
        lines.append("from sklearn.ensemble import " + ", ".join(sorted(ensemble)))
    if uses_linear or uses_forest:
        lines.append("from sklearn.impute import SimpleImputer")
    if uses_linear:
        lines.append(
            "from sklearn.linear_model import "
            + ("LogisticRegression" if task.is_classification else "Ridge")
        )
    if strategy == "search":
        metric_import = {
            "roc_auc": "roc_auc_score",
            "accuracy": "accuracy_score",
            "f1": "f1_score",
            "rmse": "mean_squared_error",
            "rmsle": "mean_squared_error",
        }[task.metric]
        lines.append(f"from sklearn.metrics import {metric_import}")
        if not task.date_column:
            lines.append("from sklearn.model_selection import train_test_split")
    if strategy == "cv_select":
        if task.date_column:
            splitter = "TimeSeriesSplit"
        elif task.is_classification:
            splitter = "StratifiedKFold"
        else:
            splitter = "KFold"
        lines.append(f"from sklearn.model_selection import {splitter}, cross_val_score")
    lines.append("from sklearn.pipeline import Pipeline")
    encoders = []
    if uses_linear or uses_forest:
        encoders.append("OneHotEncoder")
    if uses_boost:
        encoders.append("OrdinalEncoder")
    if uses_linear:
        encoders.append("StandardScaler")
    lines.append("from sklearn.preprocessing import " + ", ".join(encoders))
    return lines


def _draw_params(rng: random.Random) -> dict:
    return {
        "C": rng.choice((0.3, 1.0, 3.0)),
        "alpha": rng.choice((0.3, 1.0, 3.0, 10.0)),
        "forest": rng.choice(("RandomForest", "ExtraTrees")),
        "n_estimators": rng.choice((200, 300, 400)),
        "min_samples_leaf": rng.choice((1, 2, 5)),
        "max_iter": rng.choice((200, 300, 400)),
        "learning_rate": rng.choice((0.05, 0.08, 0.1)),
        "max_depth": rng.choice((None, 4, 6)),
        "l2": rng.choice((0.0, 0.1, 1.0)),
        "search_model": rng.choice(("boost", "forest")),
        "blend_weight": rng.choice((0.3, 0.4, 0.5)),
        "explicit_columns": rng.random() < 0.5,
        "count_missing": rng.random() < 0.5,
    }


def render_solution(
    task: TaskView, strategy: str, rng: random.Random | None = None
) -> Solution:
    """Write the solution script for *task* using *strategy*."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy!r}")
    params = _draw_params(rng or random.Random(0))
    count_missing = strategy == "boost" and params["count_missing"]

    lines: list[str] = ["import numpy as np", "import pandas as pd"]
    lines += _imports(strategy, task, params)
    lines += ["", "SEED = 42", f"TARGET = {_py(task.target)}"]
    if task.id_column:
        lines.append(f"ID_COL = {_py(task.id_column)}")
    if task.date_column:
        lines.append(f"DATE_COL = {_py(task.date_column)}")

    extra_numeric = list(DATE_PARTS) if task.date_column else []
    if count_missing:
        extra_numeric.append("n_missing")
    explicit = params["explicit_columns"]
    if explicit:
        lines.append(f"NUMERIC = {_py(list(task.numeric_columns) + extra_numeric)}")
        lines.append(f"CATEGORICAL = {_py(list(task.categorical_columns))}")
    lines.append("")

    read_kwargs = ", dtype={ID_COL: str}" if task.id_column else ""
    lines.append(f'train = pd.read_csv("train_local.csv"{read_kwargs})')
    lines.append(f'val = pd.read_csv("val.csv"{read_kwargs})')
    lines.append("")

    # --- feature preparation ------------------------------------------
    # val.csv has no target column (the benchmark holds the answers
    # back), so the drop must not fail when the target is absent.
    drop = "[TARGET, ID_COL]" if task.id_column else "[TARGET]"
    lines.append("")
    lines.append("def prepare(df):")
    lines.append(f'    out = df.drop(columns={drop}, errors="ignore").copy()')
    if count_missing:
        lines.append('    out["n_missing"] = out.isna().sum(axis=1)')
    if task.date_column:
        lines.append("    dates = pd.to_datetime(out[DATE_COL])")
        lines.append('    out["month"] = dates.dt.month')
        lines.append('    out["day_of_week"] = dates.dt.dayofweek')
        lines.append('    out["day_of_year"] = dates.dt.dayofyear')
        lines.append("    out = out.drop(columns=[DATE_COL])")
    if explicit:
        lines.append(
            '    out[CATEGORICAL] = out[CATEGORICAL].fillna("missing").astype(str)'
        )
        lines.append("    return out[NUMERIC + CATEGORICAL]")
    else:
        lines.append("    return out")
    lines.append("")
    lines.append("")
    lines.append("X_train, X_val = prepare(train), prepare(val)")
    if not explicit:
        lines.append(
            "NUMERIC = [c for c in X_train.columns "
            "if pd.api.types.is_numeric_dtype(X_train[c])]"
        )
        lines.append("CATEGORICAL = [c for c in X_train.columns if c not in NUMERIC]")
        lines.append("for frame in (X_train, X_val):")
        lines.append(
            '    frame[CATEGORICAL] = frame[CATEGORICAL].fillna("missing").astype(str)'
        )
    if task.metric == "rmsle":
        lines.append("y_train = np.log1p(train[TARGET].clip(lower=0))")
    else:
        lines.append("y_train = train[TARGET]")
    lines.append("")

    # --- model ------------------------------------------------------------
    if strategy == "linear":
        lines.append(f"prep = {_LINEAR_PREP}")
        lines.append(
            f'model = Pipeline([("prep", prep), ("model", {_linear_estimator(task, params)})])'
        )
        lines.append("model.fit(X_train, y_train)")
        lines.append(f"preds = {_predict_expr(task, 'model', 'X_val')}")
    elif strategy == "forest":
        lines.append(f"prep = {_FOREST_PREP}")
        lines.append(
            f'model = Pipeline([("prep", prep), ("model", {_forest_estimator(task, params)})])'
        )
        lines.append("model.fit(X_train, y_train)")
        lines.append(f"preds = {_predict_expr(task, 'model', 'X_val')}")
    elif strategy == "boost":
        lines.append(f"prep = {_BOOST_PREP}")
        lines.append(
            f'model = Pipeline([("prep", prep), ("model", {_boost_estimator(task, params)})])'
        )
        lines.append("model.fit(X_train, y_train)")
        lines.append(f"preds = {_predict_expr(task, 'model', 'X_val')}")
    elif strategy == "cv_select":
        lines.append("candidates = {")
        lines.append('    "linear": Pipeline([')
        lines.append(f'        ("prep", {_indent(_LINEAR_PREP, 8).lstrip()}),')
        lines.append(f'        ("model", {_linear_estimator(task, params)}),')
        lines.append("    ]),")
        lines.append('    "boosting": Pipeline([')
        lines.append(f'        ("prep", {_indent(_BOOST_PREP, 8).lstrip()}),')
        lines.append(f'        ("model", {_boost_estimator(task, params)}),')
        lines.append("    ]),")
        lines.append("}")
        if task.date_column:
            lines.append("# Rows are in time order, so validate on later folds only.")
            lines.append("cv = TimeSeriesSplit(n_splits=3)")
        elif task.is_classification:
            lines.append("cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)")
        else:
            lines.append("cv = KFold(n_splits=3, shuffle=True, random_state=SEED)")
        lines.append("cv_scores = {")
        lines.append(
            "    name: cross_val_score(pipe, X_train, y_train, cv=cv, "
            f'scoring="{_SCORING[task.metric]}").mean()'
        )
        lines.append("    for name, pipe in candidates.items()")
        lines.append("}")
        lines.append("best_name = max(cv_scores, key=cv_scores.get)")
        lines.append(
            'print("cv scores:", {name: round(float(score), 4) '
            "for name, score in cv_scores.items()})"
        )
        lines.append('print("selected:", best_name)')
        lines.append("model = candidates[best_name].fit(X_train, y_train)")
        lines.append(f"preds = {_predict_expr(task, 'model', 'X_val')}")
    elif strategy == "search":
        if task.date_column:
            lines.append("# Rows are in time order: hold out the last 20% of the train split.")
            lines.append("cut = int(len(X_train) * 0.8)")
            lines.append("X_fit, X_hold = X_train.iloc[:cut], X_train.iloc[cut:]")
            lines.append("y_fit, y_hold = y_train.iloc[:cut], y_train.iloc[cut:]")
        else:
            stratify = ", stratify=y_train" if task.is_classification else ""
            lines.append("X_fit, X_hold, y_fit, y_hold = train_test_split(")
            lines.append(
                f"    X_train, y_train, test_size=0.2, random_state=SEED{stratify}"
            )
            lines.append(")")
        lines.append("")
        if params["search_model"] == "boost":
            lines.append("grid = [")
            for depth, rate in ((3, 0.1), (6, 0.1), (None, 0.05), (4, 0.05)):
                lines.append(f'    {{"max_depth": {depth}, "learning_rate": {rate}}},')
            lines.append("]")
            estimator = _boost_estimator(
                task, params, extra=f"max_iter={params['max_iter']}, **params"
            )
            prep = _BOOST_PREP
        else:
            lines.append("grid = [")
            for leaf, features in ((1, 1.0), (3, 1.0), (1, 0.5), (5, 0.5)):
                lines.append(
                    f'    {{"min_samples_leaf": {leaf}, "max_features": {features}}},'
                )
            lines.append("]")
            estimator = _forest_estimator(
                task, params, extra=f"n_estimators={params['n_estimators']}, **params"
            )
            prep = _FOREST_PREP
        lines.append("")
        lines.append("")
        lines.append("def make_model(params):")
        lines.append("    return Pipeline([")
        lines.append(f'        ("prep", {_indent(prep, 8).lstrip()}),')
        lines.append(f'        ("model", {estimator}),')
        lines.append("    ])")
        lines.append("")
        lines.append("")
        lines.append("def holdout_score(model):")
        if task.metric == "roc_auc":
            lines.append(
                "    return roc_auc_score(y_hold, model.predict_proba(X_hold)[:, 1])"
            )
        elif task.metric == "accuracy":
            lines.append("    return accuracy_score(y_hold, model.predict(X_hold))")
        elif task.metric == "f1":
            lines.append("    return f1_score(y_hold, model.predict(X_hold))")
        else:
            lines.append("    # Negative RMSE, so a higher score is always better.")
            lines.append(
                "    return -mean_squared_error(y_hold, model.predict(X_hold)) ** 0.5"
            )
        lines.append("")
        lines.append("")
        lines.append("results = []")
        lines.append("for params in grid:")
        lines.append("    score = holdout_score(make_model(params).fit(X_fit, y_fit))")
        lines.append("    results.append((score, params))")
        lines.append('    print("holdout", params, round(float(score), 4))')
        lines.append("best_score, best_params = max(results, key=lambda item: item[0])")
        lines.append('print("selected:", best_params)')
        lines.append("model = make_model(best_params).fit(X_train, y_train)")
        lines.append(f"preds = {_predict_expr(task, 'model', 'X_val')}")
    else:  # blend
        weight = params["blend_weight"]
        lines.append(f"W_LINEAR = {weight}")
        lines.append("linear = Pipeline([")
        lines.append(f'    ("prep", {_indent(_LINEAR_PREP, 4).lstrip()}),')
        lines.append(f'    ("model", {_linear_estimator(task, params)}),')
        lines.append("]).fit(X_train, y_train)")
        lines.append("boosted = Pipeline([")
        lines.append(f'    ("prep", {_indent(_BOOST_PREP, 4).lstrip()}),')
        lines.append(f'    ("model", {_boost_estimator(task, params)}),')
        lines.append("]).fit(X_train, y_train)")
        if task.metric == "roc_auc":
            lines.append(
                "preds = W_LINEAR * linear.predict_proba(X_val)[:, 1] "
                "+ (1 - W_LINEAR) * boosted.predict_proba(X_val)[:, 1]"
            )
        elif task.is_classification:
            lines.append(
                "proba = W_LINEAR * linear.predict_proba(X_val) "
                "+ (1 - W_LINEAR) * boosted.predict_proba(X_val)"
            )
            lines.append("preds = linear.classes_[proba.argmax(axis=1)]")
        elif task.metric == "rmsle":
            lines.append(
                "blended_log = W_LINEAR * linear.predict(X_val) "
                "+ (1 - W_LINEAR) * boosted.predict(X_val)"
            )
            lines.append("preds = np.clip(np.expm1(blended_log), 0, None)")
        else:
            lines.append(
                "preds = W_LINEAR * linear.predict(X_val) "
                "+ (1 - W_LINEAR) * boosted.predict(X_val)"
            )

    # --- output contract --------------------------------------------------
    lines.append("")
    ids = "val[ID_COL]" if task.id_column else "np.arange(len(val))"
    lines.append(f'submission = pd.DataFrame({{"id": {ids}, "prediction": preds}})')
    lines.append('submission.to_csv("predictions.csv", index=False)')
    lines.append('print("wrote predictions.csv with", len(submission), "rows")')

    # Collapse the doubled blank lines left around optional blocks.
    code_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run > 2:
                continue
        else:
            blank_run = 0
        code_lines.append(line)
    code = "\n".join(code_lines) + "\n"

    return Solution(
        strategy=strategy,
        category=STRATEGY_CATEGORY[strategy],
        code=code,
        reasoning_summary=_reasoning(task, strategy, params),
    )


def _reasoning(task: TaskView, strategy: str, params: dict) -> str:
    approach = {
        "linear": "A regularised linear baseline: median-imputed, scaled numeric "
        "columns and one-hot categorical columns, fit on train_local.csv only.",
        "forest": f"A {params['forest']} ensemble on median-imputed numeric columns "
        "and one-hot categorical columns, fit on train_local.csv only.",
        "boost": "Histogram gradient boosting, which handles missing numeric values "
        "natively, with ordinal-encoded categorical columns, fit on train_local.csv only.",
        "cv_select": "A linear model and a gradient-boosting model are compared with "
        "3-fold cross-validation on train_local.csv, and the better one is refit on "
        "the whole train split.",
        "search": "A small parameter grid is scored on a holdout cut from "
        "train_local.csv, and the best setting is refit on the whole train split.",
        "blend": "A linear model and a gradient-boosting model are both fit on "
        "train_local.csv and their predictions are blended.",
    }[strategy]
    parts = [approach, _METRIC_SENTENCE[task.metric]]
    if task.date_column:
        parts.append(
            f"The {task.date_column} column is turned into month, weekday and "
            "day-of-year features."
        )
    if task.id_column:
        parts.append(f"Ids come from the {task.id_column} column.")
    else:
        parts.append("There is no id column, so ids are the 0-based row positions in val.csv.")
    return " ".join(parts)
