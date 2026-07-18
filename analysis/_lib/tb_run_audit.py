"""Reusable Terminal-Bench run audit helpers for exploratory analysis."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = REPO_ROOT / "results" / "terminal_bench" / "core"
HARBOR_ROOT = REPO_ROOT / "results" / "terminal_bench" / "_harbor_jobs" / "core"
EXPLORATORY_DATA = REPO_ROOT / "analysis" / "exploratory" / "data"

API_EXC_TYPES = frozenset(
    {
        "ClientError",
        "ConnectError",
        "RemoteProtocolError",
        "ReadTimeout",
        "WriteTimeout",
        "TimeoutException",
        "AgentTimeoutError",
    }
)

SETUP_MSG_PATTERNS = [
    (re.compile(r"(?i)requires Python in the task image|none found"), "no_python"),
    (re.compile(r"(?i)incompatible with.*log-guard|Requires-Python|requires-python"), "python_version"),
    (re.compile(r"(?i)lg wheel install failed|No module named pip"), "wheel_install"),
    (re.compile(r"(?i)Dependency resolution failure"), "dep_resolution"),
]


def exploratory_data_dir(*, ensure: bool = True) -> Path:
    if ensure:
        EXPLORATORY_DATA.mkdir(parents=True, exist_ok=True)
    return EXPLORATORY_DATA


def core_run_dir(architecture: str, stamp: str) -> Path:
    return CORE_ROOT / architecture / stamp


def harbor_job_dir(architecture: str, stamp: str) -> Path:
    return HARBOR_ROOT / architecture / stamp


def load_run(run_dir: Path) -> dict[str, Any]:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    harbor_cfg = None
    hj = run_dir / "harbor_job_config.json"
    if hj.exists():
        harbor_cfg = json.loads(hj.read_text(encoding="utf-8"))
    return {"dir": run_dir, "metrics": metrics, "config": config, "harbor_cfg": harbor_cfg}


def task_map(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {t["task"]: t for t in metrics["terminal_bench"]["per_task"]}


def max_iterations(data: dict[str, Any]) -> int | None:
    agents = (data.get("harbor_cfg") or {}).get("agents") or []
    if agents:
        return (agents[0].get("kwargs") or {}).get("max_iterations")
    return None


def classify_setup_message(msg: str) -> str | None:
    for pat, label in SETUP_MSG_PATTERNS:
        if pat.search(msg):
            return label
    return None


def iter_harbor_trial_results(job_dir: Path) -> list[dict[str, Any]]:
    if not job_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for p in sorted(job_dir.iterdir()):
        rj = p / "result.json"
        if not (p.is_dir() and rj.exists()):
            continue
        data = json.loads(rj.read_text(encoding="utf-8"))
        exc = data.get("exception_info") or {}
        vr = data.get("verifier_result") or {}
        rewards = vr.get("rewards") if isinstance(vr, dict) else None
        reward = None
        if isinstance(rewards, dict) and rewards:
            reward = next(iter(rewards.values()))
        ar = data.get("agent_result") or {}
        meta = ar.get("metadata") if isinstance(ar, dict) else {}
        msg = exc.get("exception_message") or ""
        rows.append(
            {
                "trial": p.name,
                "task_name": data.get("task_name"),
                "exception_type": exc.get("exception_type"),
                "exception_message": msg[:500] if msg else None,
                "setup_class": classify_setup_message(msg) if msg else None,
                "reward": reward,
                "steps": (meta or {}).get("steps") if isinstance(meta, dict) else None,
                "lg_rate": (meta or {}).get("lg_invocation_rate") if isinstance(meta, dict) else None,
                "mechanical_api": exc.get("exception_type") in API_EXC_TYPES,
            }
        )
    return rows


def job_level_stats(job_dir: Path) -> dict[str, Any] | None:
    rj = job_dir / "result.json"
    if not rj.exists():
        return None
    top = json.loads(rj.read_text(encoding="utf-8"))
    stats = top.get("stats") or {}
    evals = stats.get("evals") or {}
    # evals values may be dict; reward_stats.reward values are lists
    first_eval = next(iter(evals.values()), None) if isinstance(evals, dict) else None
    return {
        "n_completed_trials": stats.get("n_completed_trials"),
        "n_errored_trials": stats.get("n_errored_trials"),
        "n_input_tokens": stats.get("n_input_tokens"),
        "n_output_tokens": stats.get("n_output_tokens"),
        "exception_stats": (first_eval or {}).get("exception_stats") if isinstance(first_eval, dict) else None,
        "n_trials": (first_eval or {}).get("n_trials") if isinstance(first_eval, dict) else None,
        "n_errors": (first_eval or {}).get("n_errors") if isinstance(first_eval, dict) else None,
        "started_at": top.get("started_at"),
        "finished_at": top.get("finished_at"),
    }


def summarize_run(architecture: str, stamp: str) -> dict[str, Any]:
    run_dir = core_run_dir(architecture, stamp)
    data = load_run(run_dir)
    tb = data["metrics"]["terminal_bench"]
    phases = (data["metrics"].get("phases") or {}).get("compression") or {}
    cap = max_iterations(data)
    per = tb["per_task"]
    outcomes: Counter[str] = Counter()
    buckets: Counter[str] = Counter()
    rows = []
    for t in per:
        passed = t.get("passed")
        if passed is True:
            outcomes["passed_true"] += 1
        elif passed is False:
            outcomes["passed_false"] += 1
        else:
            outcomes["passed_null"] += 1
        steps = t.get("steps") or 0
        hit_cap = bool(cap and steps >= cap)
        if steps == 0:
            buckets["0_steps"] += 1
        elif hit_cap:
            buckets[f"hit_cap_{cap}"] += 1
        elif steps <= 5:
            buckets["1_to_5"] += 1
        elif steps <= 14:
            buckets["6_to_14"] += 1
        else:
            buckets["15_to_cap"] += 1
        rows.append(
            {
                "task": t["task"],
                "steps": t.get("steps"),
                "passed": passed,
                "reward": t.get("reward"),
                "ratio": t.get("compression_ratio"),
                "distill": t.get("distill_calls"),
                "lg_invocations": t.get("lg_invocations"),
                "raw": t.get("raw_chars_total"),
                "compressed": t.get("compressed_chars_total"),
                "hit_cap": hit_cap,
            }
        )

    job = harbor_job_dir(architecture, stamp)
    trials = iter_harbor_trial_results(job)
    exc_counts: Counter[str] = Counter()
    setup_counts: Counter[str] = Counter()
    mechanical = []
    setup_fails = []
    for tr in trials:
        et = tr.get("exception_type") or "no_exception"
        exc_counts[et] += 1
        if tr.get("setup_class"):
            setup_counts[tr["setup_class"]] += 1
            setup_fails.append(tr)
        if tr.get("mechanical_api"):
            mechanical.append(tr)

    passes = [r for r in rows if r["passed"] is True]
    scored_fails = [r for r in rows if r["passed"] is False]
    return {
        "architecture": architecture,
        "stamp": stamp,
        "run_dir": str(run_dir),
        "model": data["config"].get("model"),
        "parser_model": data["config"].get("parser_model"),
        "compression_mode_config": data["config"].get("compression_mode"),
        "compression_mode_metrics": tb.get("compression_mode"),
        "max_iterations": cap,
        "tasks_passed": tb.get("tasks_passed"),
        "tasks_total": tb.get("tasks_total"),
        "bash_steps": tb.get("bash_steps"),
        "lg_invocations": tb.get("lg_invocations"),
        "lg_invocation_rate": tb.get("lg_invocation_rate"),
        "outcomes": dict(outcomes),
        "step_buckets": dict(buckets),
        "phases": {
            "mode": phases.get("mode"),
            "intercepts": phases.get("intercepts"),
            "compression_ratio": phases.get("compression_ratio"),
            "distill_calls": phases.get("distill_calls"),
            "raw_chars_total": phases.get("raw_chars_total"),
            "compressed_chars_total": phases.get("compressed_chars_total"),
            "percentiles": phases.get("percentiles"),
        },
        "harbor_job": job_level_stats(job),
        "exception_counts": dict(exc_counts),
        "setup_counts": dict(setup_counts),
        "mechanical_failures": mechanical,
        "setup_failures": setup_fails,
        "passes": passes,
        "scored_fails": scored_fails,
        "per_task": rows,
    }


def apple_to_apple(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    tasks: list[str] | None = None,
) -> list[dict[str, Any]]:
    lm = {r["task"]: r for r in left["per_task"]}
    rm = {r["task"]: r for r in right["per_task"]}
    keys = tasks or sorted(set(lm) | set(rm))
    out = []
    for task in keys:
        out.append({"task": task, "left": lm.get(task), "right": rm.get(task)})
    return out


def write_json(name: str, payload: Any) -> Path:
    path = exploratory_data_dir() / name
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
