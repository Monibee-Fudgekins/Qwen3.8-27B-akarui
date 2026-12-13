"""Weekly training rows: generate a batch, then check and add it.

Usage:
    # 1. Generate (needs pandas + scikit-learn; runs solutions in the sandbox)
    python scripts/weekly_data.py generate --count 60 --out out/new_rows.jsonl \\
        --report out/generate_report.json

    # 2. Check and add (standard library only; executes nothing)
    python scripts/weekly_data.py merge --new out/new_rows.jsonl

``generate`` builds this ISO week's synthetic tasks, writes a solution
for each from the committed templates, runs it for real in the executor
sandbox and keeps the rows whose submission is valid and beats the
trivial reference. ``merge`` validates the batch, drops duplicates,
appends the rest to ``data/train.jsonl`` and writes the next dataset
version (manifest, build manifest, ``dataset.version`` in the config).
``merge`` fails closed: one bad row and nothing is written.

The weekly workflow (.github/workflows/weekly-data.yml) runs the two
steps in separate jobs, so the job that can push never runs generated
code. Neither step reads, writes or prints credentials, and neither
touches Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.synthetic_tasks import current_week, parse_week  # noqa: E402
from src.data.weekly_merge import (  # noqa: E402
    DEFAULT_MAX_NEW,
    DEFAULT_MAX_TOTAL,
    MergeError,
    merge_weekly_rows,
)


def _write_outputs(path: str | None, values: dict) -> None:
    """Append ``key=value`` lines to a GitHub Actions output file."""
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def cmd_generate(args: argparse.Namespace) -> int:
    # Imported here so ``merge`` stays importable without the solver stack.
    from src.data.weekly_rows import generate_rows, write_rows

    week = args.week or current_week()
    try:
        parse_week(week)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.count < 1 or args.count > DEFAULT_MAX_NEW:
        print(f"ERROR: --count must be between 1 and {DEFAULT_MAX_NEW}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="akarui-weekly-") as temp_dir:
        work_root = Path(args.work_dir) if args.work_dir else Path(temp_dir)
        rows, report = generate_rows(
            week, args.count, work_root, start_index=args.start_index
        )
    write_rows(rows, args.out)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"week {week}: kept {report['kept']} of {report['requested']} rows "
        f"-> {args.out}"
    )
    for task in report["tasks"]:
        if not task["kept"]:
            reasons = "; ".join(
                str(attempt.get("reason")) for attempt in task["attempts"]
            )
            print(f"  skipped {task['competition_id']}: {reasons}")
    _write_outputs(args.github_output, {"week": week, "kept": report["kept"]})
    if not rows:
        print("ERROR: no row passed; refusing to hand over an empty batch", file=sys.stderr)
        return 1
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    week = args.week or current_week()
    try:
        report = merge_weekly_rows(
            new_rows_path=args.new,
            train_path=args.train,
            config_path=args.config,
            manifests_dir=args.manifests,
            benchmark_path=args.benchmark,
            schema_path=args.schema,
            week=week,
            max_new=args.max_new,
            max_total=args.max_total,
            dry_run=args.dry_run,
        )
    except MergeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    _write_outputs(
        args.github_output,
        {
            "added": report["added"],
            "rows_after": report["rows_after"],
            "dataset_version": report["dataset_version"],
            "written": str(report["written"]).lower(),
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and merge the weekly training rows."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="Generate and score this week's rows")
    generate.add_argument("--week", default="", help="ISO week like 2026-W51 (default: now, UTC)")
    generate.add_argument("--count", type=int, default=60, help="Tasks to generate")
    generate.add_argument("--start-index", type=int, default=0, help="First task index")
    generate.add_argument("--out", required=True, help="Where to write the new rows (JSONL)")
    generate.add_argument("--report", default="", help="Where to write the JSON report")
    generate.add_argument("--work-dir", default="", help="Keep task files here (default: temp dir)")
    generate.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT", ""))
    generate.set_defaults(func=cmd_generate)

    merge = sub.add_parser("merge", help="Check a batch and add it to the training file")
    merge.add_argument("--new", required=True, help="New rows (JSONL) from 'generate'")
    merge.add_argument("--week", default="", help="ISO week the batch is for (default: now, UTC)")
    merge.add_argument("--train", default=str(REPO_ROOT / "data" / "train.jsonl"))
    merge.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    merge.add_argument("--manifests", default=str(REPO_ROOT / "data" / "manifests"))
    merge.add_argument(
        "--benchmark", default=str(REPO_ROOT / "evaluation" / "benchmark_manifest.json")
    )
    merge.add_argument(
        "--schema", default=str(REPO_ROOT / "data" / "schemas" / "trajectory.schema.json")
    )
    merge.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    merge.add_argument("--max-total", type=int, default=DEFAULT_MAX_TOTAL)
    merge.add_argument("--dry-run", action="store_true", help="Check only; write nothing")
    merge.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT", ""))
    merge.set_defaults(func=cmd_merge)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, else 1."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
