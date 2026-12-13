"""Decide how a weekly Akarui cycle starts, and record that it started.

The weekly workflow (``.github/workflows/weekly-training.yml``) calls
this script twice:

``resolve-mode``
    Pick the cycle mode before anything is triggered.

    * A manual dispatch runs the mode the person chose (``candidate``
      when the input is empty). Nothing here overrides an explicit
      choice.
    * A scheduled run measures the base model first: with no measured
      champion and no measured baseline the promotion gate has nothing
      to compare a candidate against (``resolve_reference`` returns
      ``none`` and every decision is ``blocked``), so training a
      candidate that week cannot produce a promotable result. The
      scheduled run therefore runs in ``base`` mode until
      ``evaluation/baseline_results.json`` holds a measured score, and
      in ``candidate`` mode from then on.

    The reference files are read with the same
    ``src.evaluation.baseline.load_measured`` the gate uses, so "is
    there a reference" means the same thing here and at the gate.

``write-state``
    Write ``evaluation/akarui-cycle.json`` for the check workflow.
    Candidate mode starts at ``phase=training``; base mode starts at
    ``phase=eval`` (the eval kernel was just triggered). A weekly-quota
    refusal of the kernel that this mode triggers -- the training
    kernel in candidate mode, the eval kernel in base mode -- records
    ``phase=idle`` so the check workflow does not wait on a kernel
    that never started.

Every decision is a pure function so it is tested without Kaggle or
GitHub (``tests/test_cycle_start.py``). No credentials are read,
written, or printed by this script, and it triggers nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.baseline import load_measured  # noqa: E402

VALID_MODES = ("candidate", "base")
DEFAULT_MODE = "candidate"
DISPATCH_EVENT = "workflow_dispatch"

DEFAULT_STATE_PATH = "evaluation/akarui-cycle.json"
DEFAULT_BASELINE_PATH = "evaluation/baseline_results.json"
DEFAULT_CHAMPION_PATH = "evaluation/champion_results.json"
DEFAULT_TRAINING_RECORD = "output/kaggle-run.json"
DEFAULT_EVAL_RECORD = "output/kaggle-eval-run.json"

TRAIN_KERNEL = "monibeefudgekins/akarui-sft-training"
EVAL_KERNELS = {
    "candidate": "monibeefudgekins/akarui-eval-candidate",
    "base": "monibeefudgekins/akarui-eval-baseline",
}


def resolve_cycle_mode(
    event_name: str,
    requested_mode: str | None,
    has_baseline: bool,
    has_champion: bool,
) -> tuple[str, str]:
    """Return ``(mode, reason)`` for a cycle about to start.

    Args:
        event_name: The GitHub event (``schedule``, ``workflow_dispatch``).
        requested_mode: The dispatch ``mode`` input; empty on a
            scheduled run.
        has_baseline: A measured base-model score is on record.
        has_champion: A measured champion score is on record.

    Raises:
        ValueError: When a manual dispatch asks for an unknown mode.
    """
    if event_name == DISPATCH_EVENT:
        mode = (requested_mode or "").strip() or DEFAULT_MODE
        if mode not in VALID_MODES:
            raise ValueError(
                f"unknown cycle mode {mode!r}; expected one of {VALID_MODES}"
            )
        return mode, "manual dispatch: the requested mode is used as given"
    if has_champion:
        return "candidate", "a measured champion exists to compare against"
    if has_baseline:
        return "candidate", "a measured baseline exists to compare against"
    return (
        "base",
        "no measured baseline or champion yet: measuring the base model "
        "first so the next candidate has a score to beat",
    )


def resolve_cycle_mode_from_files(
    event_name: str,
    requested_mode: str | None,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    champion_path: str | Path = DEFAULT_CHAMPION_PATH,
) -> tuple[str, str]:
    """:func:`resolve_cycle_mode` with the reference files read from disk.

    A missing, unparseable, or not-measured file counts as "no
    reference", exactly as the promotion gate treats it.
    """
    return resolve_cycle_mode(
        event_name,
        requested_mode,
        has_baseline=load_measured(baseline_path) is not None,
        has_champion=load_measured(champion_path) is not None,
    )


def run_record_status(path: str | Path) -> str | None:
    """The ``status`` of a trigger run record; None when unreadable."""
    record = Path(path)
    if not record.exists():
        return None
    try:
        payload = json.loads(record.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    status = payload.get("status") if isinstance(payload, dict) else None
    return status if isinstance(status, str) else None


def skipped_for_quota(
    mode: str, training_status: str | None, eval_status: str | None
) -> bool:
    """True when the kernel this mode triggers was refused for quota.

    Candidate mode triggers the training kernel; base mode triggers
    the eval kernel directly. Only that kernel's run record counts.
    """
    status = eval_status if mode == "base" else training_status
    return status == "skipped_quota"


def initial_cycle_state(mode: str, skipped_quota: bool, now: str) -> dict:
    """The cycle state the check workflow starts from.

    Raises:
        ValueError: When *mode* is not a known cycle mode.
    """
    if mode not in VALID_MODES:
        raise ValueError(
            f"unknown cycle mode {mode!r}; expected one of {VALID_MODES}"
        )
    if skipped_quota:
        return {
            "cycle": now[:10],
            "mode": mode,
            "phase": "idle",
            "reason": "skipped_quota",
            "dispatched_at": now,
            "updated_at": now,
        }
    return {
        "cycle": now[:10],
        "mode": mode,
        "phase": "eval" if mode == "base" else "training",
        "train_kernel": TRAIN_KERNEL,
        "eval_kernel": EVAL_KERNELS[mode],
        "dispatched_at": now,
        "updated_at": now,
    }


def _emit_outputs(values: dict[str, str]) -> None:
    """Append ``key=value`` lines to $GITHUB_OUTPUT when it is set."""
    out = os.environ.get("GITHUB_OUTPUT")
    if not out:
        return
    with open(out, "a") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def _cmd_resolve_mode(args: argparse.Namespace) -> int:
    try:
        mode, reason = resolve_cycle_mode_from_files(
            args.event, args.requested, args.baseline, args.champion
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - never block the weekly run
        # Anything unexpected while reading the reference files must
        # not stop the cycle: fall back to the mode the workflow ran
        # before this decision existed.
        mode = (args.requested or "").strip() or DEFAULT_MODE
        if mode not in VALID_MODES:
            mode = DEFAULT_MODE
        reason = f"could not read the reference files ({exc}); using {mode}"
        print(f"warning: {reason}", file=sys.stderr)
    print(f"cycle mode: {mode} ({reason})")
    _emit_outputs({"mode": mode})
    return 0


def _cmd_write_state(args: argparse.Namespace) -> int:
    skipped = skipped_for_quota(
        args.mode,
        run_record_status(args.training_record),
        run_record_status(args.eval_record),
    )
    now = datetime.now(timezone.utc).isoformat()
    try:
        state = initial_cycle_state(args.mode, skipped, now)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    path = Path(args.state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")
    print(f"cycle state written: phase={state['phase']} mode={args.mode}")
    _emit_outputs({"phase": state["phase"]})
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 on a refused input."""
    parser = argparse.ArgumentParser(
        description="Decide and record how a weekly Akarui cycle starts."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    resolve = sub.add_parser(
        "resolve-mode", help="Pick the cycle mode (candidate or base)."
    )
    resolve.add_argument(
        "--event", required=True, help="GitHub event name (github.event_name)"
    )
    resolve.add_argument(
        "--requested",
        default="",
        help="The dispatch 'mode' input (empty on a scheduled run)",
    )
    resolve.add_argument("--baseline", default=DEFAULT_BASELINE_PATH)
    resolve.add_argument("--champion", default=DEFAULT_CHAMPION_PATH)
    resolve.set_defaults(func=_cmd_resolve_mode)

    write = sub.add_parser(
        "write-state", help="Write the cycle state for the check workflow."
    )
    write.add_argument("--mode", required=True, help="Resolved cycle mode")
    write.add_argument("--state", default=DEFAULT_STATE_PATH)
    write.add_argument("--training-record", default=DEFAULT_TRAINING_RECORD)
    write.add_argument("--eval-record", default=DEFAULT_EVAL_RECORD)
    write.set_defaults(func=_cmd_write_state)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
