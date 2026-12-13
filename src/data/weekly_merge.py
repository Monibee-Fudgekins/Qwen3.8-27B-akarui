"""Check a batch of weekly rows and add it to the training file.

This is the only step that changes ``data/train.jsonl``. It never
executes anything from a row; it reads the batch as data and **fails
closed**: if any row in the batch breaks a rule, nothing is written.

Rules a new row must pass:

* it is a valid trajectory record (``validate_record``) and uses only
  fields the trajectory schema defines;
* its ``competition_id`` is a synthetic task id
  (``akarui-synth-...``), is not a held-out benchmark competition, and
  no held-out competition id appears anywhere in its text fields;
* it is marked as internally generated, with the generator as its
  source and the repository license;
* its code parses as Python and imports only numpy, pandas and
  scikit-learn;
* its score is a real number and its text is short enough to fit one
  training sequence.

Rows that repeat a task or a solution already in the file (or earlier
in the batch) are dropped as duplicates, which also makes re-running a
week harmless. Existing lines of the training file are never rewritten.

Each merge that adds rows writes a new dataset version: the manifest
``data/manifests/vN.json``, the build manifest ``vN-build.json`` and
the ``dataset.version`` line in ``configs/base.yaml``, so the training
run records which data it saw.

Standard library only, so the commit job needs no extra packages.
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import math
import os
import re
from pathlib import Path

from src.data.dataset_builder import _source_hash
from src.data.dataset_validation import CATEGORIES, validate_record
from src.data.deduplication import code_key, task_key
from src.data.solution_templates import ALLOWED_IMPORT_ROOTS
from src.data.synthetic_tasks import (
    LICENSE,
    MAX_ROW_CHARS,
    PROVENANCE_MARKER,
    SOURCE_URL,
    TASK_ID_PATTERN,
)

#: Largest batch a single merge accepts.
DEFAULT_MAX_NEW = 120
#: The file stops growing here. One SFT run reads 360 examples
#: (90 steps x 4), so this is a little under two runs' worth.
DEFAULT_MAX_TOTAL = 600

_VERSION_RE = re.compile(r"^v(\d+)$")
_CONFIG_VERSION_RE = re.compile(r'^(\s+version:\s*)(["\']?)v(\d+)(["\']?)(\s*(?:#.*)?)$')
_TEXT_FIELDS = (
    "competition_id",
    "task_description",
    "reasoning_summary",
    "generated_code",
    "execution_output",
    "final_outcome",
    "dataset_provenance",
    "target_definition",
    "training_validation_strategy",
)


class MergeError(ValueError):
    """The batch (or the repository state) broke a rule; nothing was written."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__(
            "weekly rows rejected, nothing written:\n- " + "\n- ".join(self.problems)
        )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path, label: str) -> list[dict]:
    """Read a JSONL file strictly; every non-empty line must be an object."""
    problems: list[str] = []
    records: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise MergeError([f"{label}: cannot read {path}: {exc}"]) from exc
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{label} line {number}: not valid JSON ({exc.msg})")
            continue
        if not isinstance(record, dict):
            problems.append(f"{label} line {number}: not a JSON object")
            continue
        records.append(record)
    if problems:
        raise MergeError(problems)
    return records


def load_held_out(benchmark_path: Path) -> list[str]:
    """Held-out competition ids from the benchmark manifest."""
    try:
        manifest = json.loads(benchmark_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MergeError([f"cannot read benchmark manifest {benchmark_path}: {exc}"]) from exc
    ids = [
        str(item.get("id") or item.get("competition_id") or "").strip()
        for item in manifest.get("held_out_competitions", [])
        if isinstance(item, dict)
    ]
    ids = [value for value in ids if value]
    if not ids:
        raise MergeError(
            [f"benchmark manifest {benchmark_path} lists no held-out competitions"]
        )
    return ids


def _import_problems(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"generated_code is not valid Python ({exc.msg}, line {exc.lineno})"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else ["<relative import>"]
        else:
            continue
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORT_ROOTS:
                problems.append(f"generated_code imports '{name}', which is not allowed")
    return problems


def check_new_row(record: dict, held_out: list[str], schema_fields: set[str]) -> list[str]:
    """All rule violations of one new row (empty list: the row is fine)."""
    problems = list(validate_record(record))
    unknown = sorted(set(record) - schema_fields)
    if unknown:
        problems.append("fields not in the trajectory schema: " + ", ".join(unknown))

    competition_id = str(record.get("competition_id") or "")
    if not TASK_ID_PATTERN.match(competition_id):
        problems.append(
            f"competition_id {competition_id!r} is not a synthetic task id (akarui-synth-...)"
        )
    lowered = {
        name: str(record.get(name) or "").lower() for name in _TEXT_FIELDS
    }
    for held in held_out:
        needle = held.lower()
        hits = [name for name, text in lowered.items() if needle in text]
        if hits:
            problems.append(
                f"held-out competition '{held}' appears in: " + ", ".join(hits)
            )

    if record.get("license") != LICENSE:
        problems.append(f"license must be {LICENSE!r}")
    if record.get("source_url") != SOURCE_URL:
        problems.append("source_url is not the synthetic task generator")
    if PROVENANCE_MARKER not in str(record.get("dataset_provenance") or ""):
        problems.append("dataset_provenance does not say the row is internally generated")

    score = record.get("validation_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        problems.append("validation_score must be a measured, finite number")

    code = record.get("generated_code")
    if isinstance(code, str) and code.strip():
        problems.extend(_import_problems(code))
        if "predictions.csv" not in code:
            problems.append("generated_code never writes predictions.csv")

    size = sum(
        len(str(record.get(name) or ""))
        for name in ("task_description", "reasoning_summary", "generated_code")
    )
    if size > MAX_ROW_CHARS:
        problems.append(f"row text is {size} characters, over the {MAX_ROW_CHARS} limit")
    return problems


def current_config_version(config_text: str) -> tuple[int, int]:
    """``(line index, version number)`` of ``dataset.version`` in the config."""
    lines = config_text.splitlines()
    in_dataset = False
    for index, line in enumerate(lines):
        if re.match(r"^dataset:\s*(#.*)?$", line):
            in_dataset = True
            continue
        if in_dataset:
            if line.strip() and not line.startswith((" ", "\t")):
                break
            match = _CONFIG_VERSION_RE.match(line)
            if match:
                return index, int(match.group(3))
    raise MergeError(['configs: no dataset.version line like version: "v0" was found'])


def bump_config_version(config_text: str, new_number: int) -> str:
    """Return the config text with only the ``dataset.version`` line changed."""
    index, _ = current_config_version(config_text)
    lines = config_text.split("\n")
    match = _CONFIG_VERSION_RE.match(lines[index])
    lines[index] = (
        f"{match.group(1)}{match.group(2)}v{new_number}{match.group(4)}{match.group(5)}"
    )
    return "\n".join(lines)


def _manifest_numbers(manifests_dir: Path) -> list[int]:
    numbers = []
    for path in manifests_dir.glob("v*.json"):
        match = _VERSION_RE.match(path.stem)
        if match:
            numbers.append(int(match.group(1)))
    return numbers


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def merge_weekly_rows(
    *,
    new_rows_path: str | Path,
    train_path: str | Path,
    config_path: str | Path,
    manifests_dir: str | Path,
    benchmark_path: str | Path,
    schema_path: str | Path,
    week: str,
    max_new: int = DEFAULT_MAX_NEW,
    max_total: int = DEFAULT_MAX_TOTAL,
    dry_run: bool = False,
    now: _dt.datetime | None = None,
) -> dict:
    """Validate the batch and append it; returns a report dict.

    Raises :class:`MergeError` (nothing written) when the batch or the
    repository state breaks a rule. When no row is new, nothing is
    written and the report says ``added: 0``.
    """
    new_rows_path, train_path = Path(new_rows_path), Path(train_path)
    config_path, manifests_dir = Path(config_path), Path(manifests_dir)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    timestamp = now.isoformat().replace("+00:00", "Z")

    held_out = load_held_out(Path(benchmark_path))
    try:
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        schema_fields = set(schema["properties"])
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise MergeError([f"cannot read trajectory schema {schema_path}: {exc}"]) from exc

    if not train_path.is_file():
        raise MergeError([f"training file not found: {train_path}"])
    existing_bytes = train_path.read_bytes()
    existing = read_jsonl(train_path, "training file")
    problems = [
        f"training file already names held-out competition '{record.get('competition_id')}'"
        for record in existing
        if str(record.get("competition_id") or "").strip() in held_out
    ]

    new_rows = read_jsonl(new_rows_path, "new rows")
    if len(new_rows) > max_new:
        problems.append(
            f"batch has {len(new_rows)} rows, more than the {max_new} allowed per merge"
        )

    try:
        config_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MergeError([f"cannot read config {config_path}: {exc}"]) from exc
    _, config_number = current_config_version(config_text)
    manifest_numbers = _manifest_numbers(manifests_dir)
    previous_manifest_path = manifests_dir / f"v{config_number}.json"
    if not previous_manifest_path.is_file():
        problems.append(
            f"manifest for the current dataset version is missing: {previous_manifest_path}"
        )
    new_number = max([config_number, *manifest_numbers]) + 1
    new_version = f"v{new_number}"

    for index, record in enumerate(new_rows, start=1):
        stamped = {**record, "dataset_version": new_version}
        for problem in check_new_row(stamped, held_out, schema_fields):
            problems.append(f"new row {index} ({record.get('competition_id')!r}): {problem}")
    if problems:
        raise MergeError(problems)

    # Duplicates: first occurrence wins, existing rows always win.
    seen_tasks = {task_key(record) for record in existing}
    seen_code = {key for key in (code_key(record) for record in existing) if key}
    accepted: list[dict] = []
    duplicates: list[dict] = []
    for record in new_rows:
        stamped = {**record, "dataset_version": new_version}
        t_key, c_key = task_key(stamped), code_key(stamped)
        if t_key in seen_tasks:
            duplicates.append({"competition_id": stamped["competition_id"], "reason": "task"})
            continue
        if c_key and c_key in seen_code:
            duplicates.append({"competition_id": stamped["competition_id"], "reason": "code"})
            continue
        seen_tasks.add(t_key)
        if c_key:
            seen_code.add(c_key)
        accepted.append(stamped)

    room = max(0, max_total - len(existing))
    over_cap = max(0, len(accepted) - room)
    accepted = accepted[:room]

    report = {
        "week": week,
        "dry_run": dry_run,
        "rows_before": len(existing),
        "offered": len(new_rows),
        "added": len(accepted),
        "duplicates": duplicates,
        "dropped_over_cap": over_cap,
        "max_total": max_total,
        "rows_after": len(existing) + len(accepted),
        "dataset_version": new_version if accepted else f"v{config_number}",
        "written": False,
    }
    if not accepted:
        return report

    new_bytes = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in accepted
    ).encode("utf-8")
    separator = b"" if not existing_bytes or existing_bytes.endswith(b"\n") else b"\n"
    merged_bytes = existing_bytes + separator + new_bytes
    merged_sha = _sha256_bytes(merged_bytes)
    all_records = existing + accepted

    category_counts: dict[str, int] = {}
    for record in all_records:
        category = record.get("category")
        if category in CATEGORIES:
            category_counts[category] = category_counts.get(category, 0) + 1

    previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
    sources = list(previous_manifest.get("sources", []))
    sources.append(
        {
            "source_url": SOURCE_URL,
            "license": LICENSE,
            "sha256": _sha256_bytes(new_bytes),
            "collected_at": timestamp,
            "filtering_decisions": (
                f"Week {week}: {len(new_rows)} internally generated rows offered, "
                f"{len(accepted)} added, {len(duplicates)} dropped as duplicates, "
                f"{over_cap} dropped at the {max_total}-row cap. Only solutions that ran "
                "in the sandbox, produced a valid predictions.csv and beat the trivial "
                "reference predictor were offered. No external data and no held-out "
                "benchmark competition data were used. sha256 is of the added rows."
            ),
        }
    )
    manifest = {
        "dataset_version": new_version,
        "created_at": timestamp,
        "sources": sources,
        "record_counts": {**dict(sorted(category_counts.items())), "total": len(all_records)},
        "sha256": merged_sha,
        "excluded_competitions": held_out,
        "notes": (
            f"{new_version}: v{config_number} plus {len(accepted)} internally generated "
            f"rows for week {week} (synthetic tabular tasks from "
            "src/data/synthetic_tasks.py; prompts built by the benchmark solver's "
            "build_prompt; every solution executed and scored in the sandbox). "
            "Earlier rows are unchanged, byte for byte. Added by the weekly data job "
            "(src/data/weekly_merge.py)."
        ),
    }
    build_manifest = {
        "dataset_version": new_version,
        "created_at": timestamp,
        "record_count": len(all_records),
        "invalid_count": 0,
        "invalid_records": [],
        "category_counts": category_counts,
        "source_hashes": [_source_hash(record) for record in all_records],
        "licenses": sorted(
            {
                str(record.get("license")).strip()
                for record in all_records
                if isinstance(record.get("license"), str) and record["license"].strip()
            }
        ),
        "sha256": merged_sha,
    }
    new_config_text = bump_config_version(config_text, new_number)

    report["manifest"] = str(manifests_dir / f"{new_version}.json")
    report["sha256"] = merged_sha
    if dry_run:
        return report

    _atomic_write(
        manifests_dir / f"{new_version}.json",
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    _atomic_write(
        manifests_dir / f"{new_version}-build.json",
        (json.dumps(build_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    _atomic_write(config_path, new_config_text.encode("utf-8"))
    _atomic_write(train_path, merged_bytes)
    report["written"] = True
    return report
