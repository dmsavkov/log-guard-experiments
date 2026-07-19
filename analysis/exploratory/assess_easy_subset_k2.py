"""Digest easy-subset TB runs for harness-vs-model report."""

from __future__ import annotations

import json
import sys
from collections import Counter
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

RUNS = [
    ("baseline_gemini", "20260718T100901Z", "baseline_k2"),
    ("v23_active_cli_baseline_v3", "20260718T085603Z", "active_k2_a"),
    ("v23_active_cli_baseline_v3", "20260718T110105Z", "active_k2_b"),
]
REF = ("baseline_gemini", "20260708T162154Z")
FOCUS = [
    "build-pmars",
    "cobol-modernization",
    "log-summary-date-ranges",
    "modernize-scientific-stack",
    "nginx-request-logging",
    "regex-log",
]


def traj_steps(run_dir: Path, task: str) -> list[dict]:
    path = run_dir / "intermediate" / task / "trajectory.jsonl"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def traj_digest(run_dir: Path, task: str, *, limit: int = 6) -> dict:
    steps = traj_steps(run_dir, task)
    routes = Counter(s.get("compression_route") or "?" for s in steps)
    ratio_gt1 = sum(
        1
        for s in steps
        if (s.get("raw_chars") or 0) > 0
        and (s.get("compressed_chars") or 0) > (s.get("raw_chars") or 0)
    )
    equal = sum(
        1
        for s in steps
        if (s.get("raw_chars") or 0) > 0
        and (s.get("compressed_chars") or 0) == (s.get("raw_chars") or 0)
    )
    preview = []
    for s in steps[:limit]:
        preview.append(
            {
                "step": s.get("step"),
                "route": s.get("compression_route"),
                "lg": s.get("lg_invoked"),
                "raw": s.get("raw_chars"),
                "comp": s.get("compressed_chars"),
                "cmd": (s.get("command") or "")[:140],
                "out": (s.get("compressed_stdout") or s.get("raw_stdout") or "")[:140],
            }
        )
    last = None
    if steps:
        s = steps[-1]
        last = {
            "step": s.get("step"),
            "cmd": (s.get("command") or "")[:180],
            "out": (s.get("compressed_stdout") or "")[:140],
        }
    return {
        "n": len(steps),
        "routes": dict(routes),
        "steps_ratio_gt1": ratio_gt1,
        "steps_raw_eq_comp": equal,
        "preview": preview,
        "last": last,
    }


def harbor_reward_map(arch: str, stamp: str) -> list[dict]:
    rows = []
    for t in iter_harbor_trial_results(harbor_job_dir(arch, stamp)):
        rows.append(
            {
                "trial": t["trial"],
                "exc": t.get("exception_type"),
                "msg": (t.get("exception_message") or "")[:200],
                "reward": t.get("reward"),
                "steps": t.get("steps"),
                "setup": t.get("setup_class"),
            }
        )
    return rows


def main() -> None:
    payload: dict = {"runs": {}, "ref_digests": {}, "new_baseline_digests": {}, "active_b_digests": {}}
    for arch, stamp, label in RUNS:
        s = summarize_run(arch, stamp)
        data = load_run(core_run_dir(arch, stamp))
        hj = data.get("harbor_cfg") or {}
        payload["runs"][label] = {
            "arch": arch,
            "stamp": stamp,
            "model": s["model"],
            "parser": s["parser_model"],
            "mode_cfg": s["compression_mode_config"],
            "max_iterations": s["max_iterations"],
            "config_k_attempts": data["config"].get("k_attempts"),
            "harbor_n_attempts": hj.get("n_attempts"),
            "n_concurrent": hj.get("n_concurrent_trials"),
            "tasks_passed": s["tasks_passed"],
            "tasks_total": s["tasks_total"],
            "outcomes": s["outcomes"],
            "phases": s["phases"],
            "exception_counts": s["exception_counts"],
            "setup_counts": s["setup_counts"],
            "lg_rate": s["lg_invocation_rate"],
            "per_task": s["per_task"],
            "harbor_trials": harbor_reward_map(arch, stamp),
        }

    ref_dir = core_run_dir(*REF)
    new_dir = core_run_dir("baseline_gemini", "20260718T100901Z")
    act_dir = core_run_dir("v23_active_cli_baseline_v3", "20260718T110105Z")
    for task in FOCUS:
        if (ref_dir / "intermediate" / task / "trajectory.jsonl").exists():
            payload["ref_digests"][task] = traj_digest(ref_dir, task)
        if (new_dir / "intermediate" / task / "trajectory.jsonl").exists():
            payload["new_baseline_digests"][task] = traj_digest(new_dir, task)
        if (act_dir / "intermediate" / task / "trajectory.jsonl").exists():
            payload["active_b_digests"][task] = traj_digest(act_dir, task)

    # route totals for active_b
    route_all: Counter[str] = Counter()
    gt1 = eq = n = 0
    for task, d in payload["active_b_digests"].items():
        for r, c in d["routes"].items():
            route_all[r] += c
        gt1 += d["steps_ratio_gt1"]
        eq += d["steps_raw_eq_comp"]
        n += d["n"]
    payload["active_b_route_totals"] = {
        "routes": dict(route_all),
        "n_steps": n,
        "raw_eq_comp": eq,
        "ratio_gt1": gt1,
    }

    path = write_json("assess_20260718_easy_subset_k2.json", payload)
    print("wrote", path)
    for label, r in payload["runs"].items():
        print(
            label,
            "model=",
            r["model"],
            "harbor_k=",
            r["harbor_n_attempts"],
            "passed=",
            r["tasks_passed"],
            r["outcomes"],
            "phases_ratio=",
            (r["phases"] or {}).get("compression_ratio"),
            "exc=",
            r["exception_counts"],
        )
        for t in r["harbor_trials"]:
            print(" ", t["trial"][:42], "rew", t["reward"], "exc", t["exc"], "setup", t["setup"])


if __name__ == "__main__":
    main()
