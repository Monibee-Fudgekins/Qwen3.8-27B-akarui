"""Tests for how a weekly cycle starts (scripts/cycle_start.py).

Runs without network, Kaggle, or GitHub. Pins three things:

* the mode decision -- a scheduled run measures the base model until
  a measured baseline or champion exists, a manual dispatch runs the
  mode it was given;
* the cycle state the check workflow starts from, including a quota
  refusal of the kernel that the mode triggers;
* the workflow wiring -- every mode-dependent step of
  weekly-training.yml reads the resolved mode, never the raw dispatch
  input (which is empty on a scheduled run).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cycle_start

ROOT = Path(__file__).resolve().parent.parent
WEEKLY = ROOT / ".github" / "workflows" / "weekly-training.yml"
CHECK = ROOT / ".github" / "workflows" / "check-training.yml"

NOT_MEASURED = {"model": "base", "status": "not_measured", "normalized_score": None}
MEASURED = {
    "model": "base",
    "status": "measured",
    "normalized_score": 0.41,
    "results": [{"competition_id": "c1", "normalized_score": 0.41}],
}


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text)
    return path


# --- mode decision (pure) -------------------------------------------------


def test_schedule_without_any_reference_measures_the_base_model():
    mode, reason = cycle_start.resolve_cycle_mode(
        "schedule", "", has_baseline=False, has_champion=False
    )
    assert mode == "base"
    assert "base model" in reason


def test_schedule_with_measured_baseline_trains_a_candidate():
    mode, _ = cycle_start.resolve_cycle_mode(
        "schedule", "", has_baseline=True, has_champion=False
    )
    assert mode == "candidate"


def test_schedule_with_champion_trains_a_candidate():
    for has_baseline in (True, False):
        mode, _ = cycle_start.resolve_cycle_mode(
            "schedule", "", has_baseline=has_baseline, has_champion=True
        )
        assert mode == "candidate"


@pytest.mark.parametrize("requested", ["candidate", "base"])
@pytest.mark.parametrize("has_baseline", [True, False])
@pytest.mark.parametrize("has_champion", [True, False])
def test_manual_dispatch_mode_always_wins(requested, has_baseline, has_champion):
    mode, _ = cycle_start.resolve_cycle_mode(
        "workflow_dispatch", requested,
        has_baseline=has_baseline, has_champion=has_champion,
    )
    assert mode == requested


def test_manual_dispatch_without_a_mode_is_candidate():
    for requested in ("", None, "  "):
        mode, _ = cycle_start.resolve_cycle_mode(
            "workflow_dispatch", requested,
            has_baseline=False, has_champion=False,
        )
        assert mode == "candidate"


def test_manual_dispatch_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="unknown cycle mode"):
        cycle_start.resolve_cycle_mode(
            "workflow_dispatch", "champion",
            has_baseline=True, has_champion=True,
        )


def test_schedule_ignores_a_stray_requested_mode():
    # A scheduled run has no inputs; a stray value must not steer it.
    mode, _ = cycle_start.resolve_cycle_mode(
        "schedule", "candidate", has_baseline=False, has_champion=False
    )
    assert mode == "base"


# --- mode decision from the reference files --------------------------------


def test_from_files_shipped_template_counts_as_no_baseline(tmp_path: Path):
    baseline = _write(tmp_path / "baseline_results.json", NOT_MEASURED)
    mode, _ = cycle_start.resolve_cycle_mode_from_files(
        "schedule", "", baseline, tmp_path / "champion_results.json"
    )
    assert mode == "base"


def test_from_files_missing_and_unparseable_count_as_no_reference(tmp_path: Path):
    baseline = _write(tmp_path / "baseline_results.json", "{not json")
    mode, _ = cycle_start.resolve_cycle_mode_from_files(
        "schedule", "", baseline, tmp_path / "missing.json"
    )
    assert mode == "base"


def test_from_files_measured_baseline_switches_to_candidate(tmp_path: Path):
    baseline = _write(tmp_path / "baseline_results.json", MEASURED)
    mode, _ = cycle_start.resolve_cycle_mode_from_files(
        "schedule", "", baseline, tmp_path / "champion_results.json"
    )
    assert mode == "candidate"


def test_from_files_measured_champion_switches_to_candidate(tmp_path: Path):
    baseline = _write(tmp_path / "baseline_results.json", NOT_MEASURED)
    champion = _write(
        tmp_path / "champion_results.json",
        {"model": "akarui-v1", "status": "measured", "normalized_score": 0.5},
    )
    mode, _ = cycle_start.resolve_cycle_mode_from_files(
        "schedule", "", baseline, champion
    )
    assert mode == "candidate"


def test_repo_as_shipped_resolves_like_its_reference_files():
    """The committed files decide; this pins the two agree today."""
    from src.evaluation.baseline import load_measured

    has_reference = any(
        load_measured(ROOT / "evaluation" / name) is not None
        for name in ("baseline_results.json", "champion_results.json")
    )
    mode, _ = cycle_start.resolve_cycle_mode_from_files(
        "schedule",
        "",
        ROOT / "evaluation" / "baseline_results.json",
        ROOT / "evaluation" / "champion_results.json",
    )
    assert mode == ("candidate" if has_reference else "base")


# --- quota skip + initial state --------------------------------------------


def test_run_record_status(tmp_path: Path):
    assert cycle_start.run_record_status(tmp_path / "missing.json") is None
    bad = _write(tmp_path / "bad.json", "{not json")
    assert cycle_start.run_record_status(bad) is None
    listy = _write(tmp_path / "list.json", [1, 2])
    assert cycle_start.run_record_status(listy) is None
    ok = _write(tmp_path / "ok.json", {"status": "skipped_quota"})
    assert cycle_start.run_record_status(ok) == "skipped_quota"


def test_quota_skip_reads_the_kernel_the_mode_triggers():
    # Candidate mode triggers training; only its record counts.
    assert cycle_start.skipped_for_quota("candidate", "skipped_quota", None)
    assert not cycle_start.skipped_for_quota("candidate", "submitted", "skipped_quota")
    # Base mode triggers the eval kernel directly.
    assert cycle_start.skipped_for_quota("base", None, "skipped_quota")
    assert not cycle_start.skipped_for_quota("base", "skipped_quota", "submitted")
    assert not cycle_start.skipped_for_quota("base", None, None)


def test_initial_state_candidate_starts_at_training():
    state = cycle_start.initial_cycle_state(
        "candidate", False, "2026-12-16T08:00:05+00:00"
    )
    assert state == {
        "cycle": "2026-12-16",
        "mode": "candidate",
        "phase": "training",
        "train_kernel": "monibeefudgekins/akarui-sft-training",
        "eval_kernel": "monibeefudgekins/akarui-eval-candidate",
        "dispatched_at": "2026-12-16T08:00:05+00:00",
        "updated_at": "2026-12-16T08:00:05+00:00",
    }


def test_initial_state_base_starts_at_eval():
    state = cycle_start.initial_cycle_state(
        "base", False, "2026-12-16T08:00:05+00:00"
    )
    assert state["phase"] == "eval"
    assert state["mode"] == "base"
    assert state["eval_kernel"] == "monibeefudgekins/akarui-eval-baseline"


@pytest.mark.parametrize("mode", ["candidate", "base"])
def test_initial_state_quota_skip_is_idle(mode):
    state = cycle_start.initial_cycle_state(mode, True, "2026-12-16T08:00:05+00:00")
    assert state["phase"] == "idle"
    assert state["reason"] == "skipped_quota"
    assert "eval_kernel" not in state


def test_initial_state_refuses_unknown_mode():
    with pytest.raises(ValueError, match="unknown cycle mode"):
        cycle_start.initial_cycle_state("champion", False, "2026-12-16T08:00:05+00:00")


def test_initial_state_matches_the_state_machine_constants():
    """The check workflow's state machine must recognise what we write."""
    import advance_cycle

    assert cycle_start.TRAIN_KERNEL == advance_cycle.TRAIN_KERNEL
    assert cycle_start.EVAL_KERNELS == advance_cycle.EVAL_KERNELS
    assert cycle_start.DEFAULT_STATE_PATH == advance_cycle.DEFAULT_STATE_PATH
    for mode in cycle_start.VALID_MODES:
        state = cycle_start.initial_cycle_state(mode, False, "2026-12-16T08:00:05+00:00")
        assert state["phase"] in advance_cycle.ACTIVE_PHASES
        skipped = cycle_start.initial_cycle_state(mode, True, "2026-12-16T08:00:05+00:00")
        assert skipped["phase"] in advance_cycle.TERMINAL_PHASES


# --- CLI ---------------------------------------------------------------------


def _outputs(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def test_cli_resolve_mode_writes_github_output(tmp_path: Path, monkeypatch):
    baseline = _write(tmp_path / "baseline_results.json", NOT_MEASURED)
    out = tmp_path / "github-output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rc = cycle_start.main([
        "resolve-mode", "--event", "schedule", "--requested", "",
        "--baseline", str(baseline),
        "--champion", str(tmp_path / "champion_results.json"),
    ])
    assert rc == 0
    assert _outputs(out) == {"mode": "base"}


def test_cli_resolve_mode_dispatch_candidate_without_baseline(tmp_path: Path, monkeypatch):
    out = tmp_path / "github-output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rc = cycle_start.main([
        "resolve-mode", "--event", "workflow_dispatch", "--requested", "candidate",
        "--baseline", str(tmp_path / "none.json"),
        "--champion", str(tmp_path / "none2.json"),
    ])
    assert rc == 0
    assert _outputs(out) == {"mode": "candidate"}


def test_cli_resolve_mode_refuses_unknown_dispatch_mode(tmp_path: Path, monkeypatch):
    out = tmp_path / "github-output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rc = cycle_start.main([
        "resolve-mode", "--event", "workflow_dispatch", "--requested", "champion",
    ])
    assert rc == 1
    assert not out.exists()


def test_cli_resolve_mode_falls_back_to_candidate_on_unexpected_error(
    tmp_path: Path, monkeypatch
):
    """An unexpected read error must not stop the weekly run."""
    def _boom(path):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cycle_start, "load_measured", _boom)
    out = tmp_path / "github-output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rc = cycle_start.main(["resolve-mode", "--event", "schedule", "--requested", ""])
    assert rc == 0
    assert _outputs(out) == {"mode": "candidate"}


def test_cli_write_state_candidate(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    state_path = tmp_path / "evaluation" / "akarui-cycle.json"
    training = _write(tmp_path / "kaggle-run.json", {"status": "submitted"})
    rc = cycle_start.main([
        "write-state", "--mode", "candidate", "--state", str(state_path),
        "--training-record", str(training),
        "--eval-record", str(tmp_path / "missing.json"),
    ])
    assert rc == 0
    state = json.loads(state_path.read_text())
    assert (state["mode"], state["phase"]) == ("candidate", "training")
    assert state["cycle"] == state["dispatched_at"][:10]


def test_cli_write_state_base_quota_skip_is_idle(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    state_path = tmp_path / "evaluation" / "akarui-cycle.json"
    eval_record = _write(tmp_path / "kaggle-eval-run.json", {"status": "skipped_quota"})
    rc = cycle_start.main([
        "write-state", "--mode", "base", "--state", str(state_path),
        "--training-record", str(tmp_path / "missing.json"),
        "--eval-record", str(eval_record),
    ])
    assert rc == 0
    state = json.loads(state_path.read_text())
    assert (state["mode"], state["phase"]) == ("base", "idle")


def test_cli_write_state_base_started(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    state_path = tmp_path / "evaluation" / "akarui-cycle.json"
    eval_record = _write(tmp_path / "kaggle-eval-run.json", {"status": "submitted"})
    rc = cycle_start.main([
        "write-state", "--mode", "base", "--state", str(state_path),
        "--training-record", str(tmp_path / "missing.json"),
        "--eval-record", str(eval_record),
    ])
    assert rc == 0
    state = json.loads(state_path.read_text())
    assert (state["mode"], state["phase"]) == ("base", "eval")


def test_cli_write_state_refuses_unknown_mode(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    state_path = tmp_path / "evaluation" / "akarui-cycle.json"
    rc = cycle_start.main([
        "write-state", "--mode", "", "--state", str(state_path),
    ])
    assert rc == 1
    assert not state_path.exists()


# --- workflow wiring ---------------------------------------------------------


def _steps(workflow: Path, job: str) -> list[dict]:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(workflow.read_text())["jobs"][job]["steps"]


def _step(steps: list[dict], name: str) -> dict:
    matches = [s for s in steps if s.get("name") == name]
    assert len(matches) == 1, f"expected exactly one step named {name!r}"
    return matches[0]


def test_weekly_workflow_resolves_the_mode_before_any_trigger():
    steps = _steps(WEEKLY, "trigger")
    names = [s.get("name") for s in steps]
    resolve = _step(steps, "Resolve cycle mode")
    assert resolve["id"] == "mode"
    assert "cycle_start.py resolve-mode" in resolve["run"]
    assert "github.event_name" in resolve["run"]
    assert "inputs.mode" in resolve["run"]
    assert "if" not in resolve  # always runs
    for later in ("Trigger Kaggle training", "Package and trigger eval kernel",
                  "Write cycle state", "Commit cycle state"):
        assert names.index("Resolve cycle mode") < names.index(later)


def test_weekly_workflow_branches_only_on_the_resolved_mode():
    """The raw dispatch input is empty on a schedule; nothing may branch on it."""
    steps = _steps(WEEKLY, "trigger")
    for step in steps:
        if step.get("name") == "Resolve cycle mode":
            continue
        text = json.dumps(step)
        assert "inputs.mode" not in text, step.get("name")
    train = _step(steps, "Trigger Kaggle training")
    assert "steps.mode.outputs.mode != 'base'" in train["if"]
    evaluate = _step(steps, "Package and trigger eval kernel")
    assert "steps.mode.outputs.mode == 'base'" in evaluate["if"]
    assert 'MODE="${{ steps.mode.outputs.mode }}"' in evaluate["run"]
    write = _step(steps, "Write cycle state")
    assert "cycle_start.py write-state" in write["run"]
    assert "steps.mode.outputs.mode" in write["run"]


def test_weekly_workflow_keeps_the_manual_mode_input():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(WEEKLY.read_text())
    # PyYAML reads the bare key `on` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    mode = triggers["workflow_dispatch"]["inputs"]["mode"]
    assert mode["options"] == ["candidate", "base"]
    assert mode["default"] == "candidate"
    assert triggers["schedule"] == [{"cron": "0 8 * * 3"}]


def test_check_workflow_closes_an_unrecordable_base_cycle():
    steps = _steps(CHECK, "check")
    names = [s.get("name") for s in steps]
    record = _step(steps, "Record measured baseline")
    assert record["id"] == "baseline"
    close = _step(steps, "Close the cycle when the baseline could not be recorded")
    assert names.index(record["name"]) < names.index(close["name"])
    assert "advance_cycle.py --mark-failed" in close["run"]
    cond = close["if"]
    assert "failure()" in cond
    assert "steps.advance.outputs.mode == 'base'" in cond
    assert "steps.baseline.conclusion == 'failure'" in cond
    assert "steps.outputs.outputs.missing_results == 'true'" in cond
    download = _step(steps, "Download kernel outputs")
    # missing_results is written only on the no-results-file branch.
    lines = [l for l in download["run"].splitlines() if "missing_results" in l]
    assert len(lines) == 1 and re.search(r'-z "\$EVAL_RESULTS"', lines[0])



def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("with_release_records", [False, True])
def test_check_workflow_commits_the_done_state(tmp_path: Path, with_release_records):
    """Run the real "mark done" step in a scratch repo with a bare origin.

    Before the first gate decision there is no releases/ directory and
    before the first promotion no champion_results.json. A single
    `git add` over all four paths staged nothing when one was missing,
    so the done state was never committed and the cycle stayed at
    phase=eval. The step must commit and push the state either way.
    """
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("needs git and bash")
    step = _step(_steps(CHECK, "check"), "Mark cycle done and commit records")
    script = step["run"].replace("python - <<", f"{sys.executable} - <<")

    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-q", str(origin))
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "evaluation").mkdir()
    state_path = repo / "evaluation" / "akarui-cycle.json"
    state_path.write_text(json.dumps({"cycle": "2026-12-13", "mode": "base", "phase": "eval"}))
    (repo / "evaluation" / "baseline_results.json").write_text(json.dumps(NOT_MEASURED))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "chore: start")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "-u", "origin", "main")

    # What the earlier steps of a completed cycle leave behind.
    (repo / "evaluation" / "baseline_results.json").write_text(json.dumps(MEASURED))
    if with_release_records:
        decisions = repo / "releases" / "gate-decisions"
        decisions.mkdir(parents=True)
        (decisions / "2026-12-13.json").write_text("{}")
        (repo / "evaluation" / "champion_results.json").write_text("{}")

    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
    }
    # GitHub Actions runs `run:` blocks with `bash -e`.
    result = subprocess.run(
        ["bash", "-e", "-c", script], cwd=repo, env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    assert _git(repo, "status", "--porcelain") == ""
    pushed = _git(tmp_path, "--git-dir", str(origin), "show", "--name-only",
                  "--format=%s", "main")
    assert pushed.startswith("chore: record weekly gate decision")
    assert "evaluation/akarui-cycle.json" in pushed
    assert "evaluation/baseline_results.json" in pushed
    if with_release_records:
        assert "releases/gate-decisions/2026-12-13.json" in pushed
        assert "evaluation/champion_results.json" in pushed
    committed = json.loads(_git(
        tmp_path, "--git-dir", str(origin), "show",
        "main:evaluation/akarui-cycle.json",
    ))
    assert committed["phase"] == "done"


def test_no_workflow_stages_records_all_or_nothing():
    """`git add a b ... || true` stages nothing if any one path is missing."""
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        for line in workflow.read_text().splitlines():
            if "git add" in line and "||" in line:
                pytest.fail(
                    f"{workflow.name}: a failing `git add` is swallowed: {line.strip()}"
                )


def test_weekly_guard_treats_every_cancel_status_as_a_dead_cycle():
    """Kaggle says CANCEL_ACKNOWLEDGED, never the word "cancelled"."""
    guard = _step(_steps(WEEKLY, "trigger"), "Check for an active cycle")
    assert '"cancel" in text' in guard["run"]
    assert '"cancelled" in text' not in guard["run"]
