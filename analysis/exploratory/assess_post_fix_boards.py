"""Assess post-fix easy-subset TB boards (baseline / passive / active×2)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis._lib.tb_run_audit import (  # noqa: E402
    core_run_dir,
    harbor_job_dir,
    iter_harbor_trial_results,
    load_run,
    summarize_run,
    write_json,
)

# Primary + fix-rerun stamps matching user's table ratios / narrative.
BOARDS = {
    "gemma_baseline": {
        "arch": "baseline_gemini",
        "primary": "20260718T131942Z",
        "fix": "20260718T222944Z",
    },
    "gemma_passive": {
        "arch": "v23_full_pipe_baseline_v3",
        "primary": "20260718T150852Z",
        "fix": "20260718T200128Z",
    },
    "gemma_active": {
        "arch": "v23_active_cli_baseline_v3",
        "primary": "20260718T201616Z",
        "fix": None,
    },
    "flash_active": {
        "arch": "v23_active_cli_baseline_v3",
        "primary": "20260718T212718Z",
        "fix": None,
    },
}


def _stamp_bundle(arch: str, stamp: str) -> dict:
    s = summarize_run(arch, stamp)
    data = load_run(core_run_dir(arch, stamp))
    trials = iter_harbor_trial_results(harbor_job_dir(arch, stamp))
    # task-level: any pass among attempts
    by_task: dict[str, list] = defaultdict(list)
    for t in s["per_task"]:
        by_task[t["task"]].append(t)
    task_any_pass = {task: any(x.get("passed") is True for x in rows) for task, rows in by_task.items()}
    scored = [t for t in s["per_task"] if t.get("passed") is not None]
    passed_trials = [t for t in scored if t.get("passed") is True]
    return {
        "stamp": stamp,
        "summary": {
            k: s[k]
            for k in (
                "model",
                "parser_model",
                "compression_mode_config",
                "max_iterations",
                "tasks_passed",
                "tasks_total",
                "outcomes",
                "phases",
                "exception_counts",
                "setup_counts",
                "lg_invocation_rate",
                "bash_steps",
                "lg_invocations",
            )
        },
        "harbor_n_attempts": (data.get("harbor_cfg") or {}).get("n_attempts"),
        "config_k": data["config"].get("k_attempts"),
        "tasks": data["config"].get("tasks"),
        "per_task": s["per_task"],
        "task_any_pass": task_any_pass,
        "scored_trials": len(scored),
        "passed_trials": len(passed_trials),
        "trials": trials,
        "mechanical": s["mechanical_failures"],
        "setup": s["setup_failures"],
    }


def _merge_board(primary: dict, fix: dict | None) -> dict:
    """Union task passes + trial counts across primary+fix (user-style board)."""
    task_pass: dict[str, bool] = dict(primary["task_any_pass"])
    per = list(primary["per_task"])
    trials = list(primary["trials"])
    mech = list(primary["mechanical"])
    setup = list(primary["setup"])
    stamps = [primary["stamp"]]
    if fix:
        stamps.append(fix["stamp"])
        for task, ok in fix["task_any_pass"].items():
            task_pass[task] = bool(task_pass.get(task)) or bool(ok)
        per.extend(fix["per_task"])
        trials.extend(fix["trials"])
        mech.extend(fix["mechanical"])
        setup.extend(fix["setup"])
    scored = [t for t in per if t.get("passed") is not None]
    passed = [t for t in scored if t.get("passed") is True]
    n_tasks = len(task_pass) or primary["summary"].get("tasks_total") or 0
    n_task_pass = sum(1 for v in task_pass.values() if v)
    return {
        "stamps": stamps,
        "task_any_pass": task_pass,
        "tasks_passed_at_least_once": n_task_pass,
        "tasks_total": n_tasks,
        "resolution_rate": round(n_task_pass / n_tasks, 4) if n_tasks else None,
        "passed_trials": len(passed),
        "scored_trials": len(scored),
        "trial_pass_rate": round(len(passed) / len(scored), 4) if scored else None,
        "mechanical_n": len(mech),
        "setup_n": len(setup),
        "mechanical": mech,
        "setup": setup,
        "per_task": per,
        "trials": trials,
    }


def _traj_fail_success_notes(arch: str, stamp: str, task: str) -> dict:
    run = core_run_dir(arch, stamp)
    path = run / "intermediate" / task / "trajectory.jsonl"
    if not path.exists():
        return {"missing": True}
    steps = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lg_true = sum(1 for s in steps if s.get("lg_invoked"))
    routes = Counter(s.get("compression_route") or "?" for s in steps)
    # confusion heuristics: lg raw/get thrash, repeated identical cmds, wrapper errors
    cmds = [(s.get("command") or "") for s in steps]
    raw_follows = sum(1 for c in cmds if "lg raw" in c or "uv run lg raw" in c)
    get_follows = sum(1 for c in cmds if "lg get" in c)
    confused_msgs = 0
    for s in steps:
        out = (s.get("compressed_stdout") or "") + (s.get("raw_stdout") or "")
        low = out.lower()
        if any(
            x in low
            for x in (
                "command not found: lg",
                "unknown command",
                "usage: lg",
                "not a valid",
                "no such file",
            )
        ):
            confused_msgs += 1
    return {
        "n_steps": len(steps),
        "lg_true": lg_true,
        "routes": dict(routes),
        "lg_raw_follows": raw_follows,
        "lg_get_follows": get_follows,
        "stdout_confusion_hits": confused_msgs,
        "first_cmds": [c[:100] for c in cmds[:4]],
        "last_cmd": cmds[-1][:120] if cmds else None,
    }


def main() -> None:
    boards = {}
    for name, spec in BOARDS.items():
        primary = _stamp_bundle(spec["arch"], spec["primary"])
        fix = _stamp_bundle(spec["arch"], spec["fix"]) if spec["fix"] else None
        merged = _merge_board(primary, fix)
        # per-task outcome table
        task_rows = []
        for task in sorted(merged["task_any_pass"]):
            attempts = [t for t in merged["per_task"] if t["task"] == task]
            task_rows.append(
                {
                    "task": task,
                    "any_pass": merged["task_any_pass"][task],
                    "attempts": [
                        {
                            "passed": a.get("passed"),
                            "steps": a.get("steps"),
                            "ratio": a.get("ratio"),
                            "lg": a.get("lg_invocations"),
                            "raw": a.get("raw"),
                            "comp": a.get("compressed"),
                        }
                        for a in attempts
                    ],
                }
            )
        # digests for pass vs fail tasks on primary
        digests = {}
        for task, ok in primary["task_any_pass"].items():
            digests[task] = {
                "primary_any_pass": ok,
                "traj": _traj_fail_success_notes(spec["arch"], spec["primary"], task),
            }
            if fix and task in fix["task_any_pass"]:
                digests[task]["fix_any_pass"] = fix["task_any_pass"][task]
                digests[task]["fix_traj"] = _traj_fail_success_notes(
                    spec["arch"], spec["fix"], task
                )

        boards[name] = {
            "arch": spec["arch"],
            "primary": primary,
            "fix": fix,
            "merged": merged,
            "task_rows": task_rows,
            "digests": digests,
        }

    path = write_json("assess_20260718_post_fix_boards.json", boards)
    print("wrote", path)
    for name, b in boards.items():
        m = b["merged"]
        print(
            f"\n{name}: stamps={m['stamps']} "
            f"tasks={m['tasks_passed_at_least_once']}/{m['tasks_total']} "
            f"({m['resolution_rate']}) trials={m['passed_trials']}/{m['scored_trials']} "
            f"({m['trial_pass_rate']}) mech={m['mechanical_n']} setup={m['setup_n']}"
        )
        print("  primary phases", b["primary"]["summary"].get("phases"))
        if b["fix"]:
            print("  fix phases", b["fix"]["summary"].get("phases"))
        for tr in m["trials"]:
            if tr.get("exc") or tr.get("setup"):
                print(
                    "  EXC",
                    tr["trial"][:40],
                    tr.get("exc"),
                    tr.get("setup"),
                    (tr.get("msg") or "")[:100],
                )
        for row in b["task_rows"]:
            print(
                " ",
                row["task"],
                "any_pass=",
                row["any_pass"],
                "attempts=",
                [(a["passed"], a["steps"], a["ratio"]) for a in row["attempts"]],
            )


if __name__ == "__main__":
    main()
