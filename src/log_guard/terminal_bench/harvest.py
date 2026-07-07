"""Harvest Harbor job results into results/terminal_bench/ layout."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from log_guard.session import RESULTS_ROOT
from log_guard.terminal_bench.constants import TB_DATASET, TB_HYPOTHESES, TB_TOPIC
from log_guard.terminal_bench.models import TerminalBenchRunConfig
from log_guard.terminal_bench.trajectory import read_trajectory


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _task_short_name(harbor_task: str) -> str:
    base = harbor_task.split("__", 1)[0]
    return base.split("/")[-1] if "/" in base else base


def harvest_harbor_job(
    *,
    job_dir: Path,
    architecture: str,
    suite: str,
    tasks: list[str],
    preliminary: bool,
    live: bool = True,
    executor_model: str | None = None,
    parser_model: str | None = None,
    run_timestamp: str | None = None,
) -> Path:
    """Copy Harbor trial artifacts + aggregate metrics into LogGuard results tree."""
    ts = run_timestamp or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RESULTS_ROOT / TB_TOPIC / suite / architecture / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    config = TerminalBenchRunConfig(
        architecture=architecture,
        dataset=TB_DATASET,
        tasks=tasks,
        preliminary=preliminary,
        dry_run=not live,
        model=executor_model or "gemini-3.1-flash-lite",
        parser_model=parser_model,
        hypotheses=TB_HYPOTHESES.get(architecture, []),
    )
    _write_json(run_dir / "config.json", config.model_dump())
    _write_json(
        run_dir / "manifest.json",
        {
            "mode": "live" if live else "dry_run",
            "harbor_job_dir": str(job_dir.resolve()),
            "python": sys.version,
            "platform": platform.platform(),
            "suite": suite,
            "timestamp": ts,
        },
    )

    # Persist harbor job config for resume
    harbor_config = job_dir / "config.json"
    if harbor_config.is_file():
        shutil.copy2(harbor_config, run_dir / "harbor_job_config.json")

    per_task: list[dict[str, Any]] = []
    # Harbor lays out trials as <task>__<id>/ directly under the job dir.
    trial_dirs = sorted(
        d for d in job_dir.iterdir()
        if d.is_dir() and "__" in d.name and d.name not in {"trials"}
    )
    if not trial_dirs:
        trials_root = job_dir / "trials"
        if trials_root.is_dir():
            trial_dirs = sorted(d for d in trials_root.iterdir() if d.is_dir())

    for trial_dir in trial_dirs:
        task_name = trial_dir.name
        short = _task_short_name(task_name)
        dest = run_dir / "intermediate" / short
        dest.mkdir(parents=True, exist_ok=True)

        agent_dir = trial_dir / "agent"
        traj_src = agent_dir / "trajectory.jsonl"
        if traj_src.is_file():
            shutil.copy2(traj_src, dest / "trajectory.jsonl")

        checkpoint = agent_dir / "checkpoint.json"
        if checkpoint.is_file():
            shutil.copy2(checkpoint, dest / "checkpoint.json")

        result_path = trial_dir / "result.json"
        passed: bool | None = None
        reward: float | None = None
        if result_path.is_file():
            shutil.copy2(result_path, dest / "harbor_result.json")
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                vr = result.get("verifier_result") or {}
                rewards = vr.get("rewards") if isinstance(vr, dict) else None
                if isinstance(rewards, dict) and rewards:
                    reward = next(iter(rewards.values()))
                    passed = bool(reward and float(reward) > 0)
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        steps = read_trajectory(dest / "trajectory.jsonl")
        raw_total = sum(s.raw_chars for s in steps)
        comp_total = sum(s.compressed_chars for s in steps)
        step_ratios = [round(s.compressed_chars / s.raw_chars, 4) if s.raw_chars else 1.0 for s in steps]
        per_task.append(
            {
                "task": short,
                "harbor_task": task_name,
                "steps": len(steps),
                "trajectory_path": f"intermediate/{short}/trajectory.jsonl",
                "raw_chars_total": raw_total,
                "compressed_chars_total": comp_total,
                "compression_ratio": round(comp_total / raw_total, 4) if raw_total else 1.0,
                "step_ratios": step_ratios,
                "distill_calls": sum(1 for s in steps if s.distill_called),
                "passed": passed,
                "reward": reward,
            }
        )

    tasks_passed = sum(1 for t in per_task if t.get("passed") is True)
    tasks_total = len(per_task) or len(tasks)
    resolution = round(tasks_passed / tasks_total, 4) if tasks_total and tasks_passed else None

    agg_raw = sum(t.get("raw_chars_total", 0) for t in per_task)
    agg_comp = sum(t.get("compressed_chars_total", 0) for t in per_task)
    
    all_ratios = []
    for t in per_task:
        all_ratios.extend(t.get("step_ratios", []))
    all_ratios.sort()
    
    p50 = all_ratios[int(len(all_ratios) * 0.50)] if all_ratios else 1.0
    p90 = all_ratios[int(len(all_ratios) * 0.90)] if all_ratios else 1.0
    p99 = all_ratios[int(len(all_ratios) * 0.99)] if all_ratios else 1.0

    metrics: dict[str, Any] = {
        "eval_suite": f"terminal_bench_{suite}",
        "terminal_bench": {
            "dataset": TB_DATASET,
            "tasks": tasks,
            "mode": "live" if live else "dry_run",
            "tasks_total": tasks_total,
            "tasks_passed": tasks_passed if per_task else None,
            "resolution_rate": resolution,
            "per_task": per_task,
            "harbor_job_dir": str(job_dir.resolve()).replace("\\", "/"),
        },
        "phases": {
            "compression": {
                "intercepts": sum(t.get("steps", 0) for t in per_task),
                "raw_chars_total": agg_raw,
                "compressed_chars_total": agg_comp,
                "compression_ratio": round(agg_comp / agg_raw, 4) if agg_raw else 1.0,
                "percentiles": {
                    "p50": p50,
                    "p90": p90,
                    "p99": p99
                },
                "distill_calls": sum(t.get("distill_calls", 0) for t in per_task),
            },
        },
        "hypotheses": config.hypotheses,
    }
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(
        run_dir / "checkpoint.json",
        {
            "run_dir": str(run_dir.relative_to(RESULTS_ROOT)).replace("\\", "/"),
            "harbor_job_dir": str(job_dir.resolve()).replace("\\", "/"),
            "architecture": architecture,
            "tasks_complete": len(per_task),
            "tasks_total": len(tasks),
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )
    logger.info("Harvested live run -> {} (passed {}/{})", run_dir, tasks_passed, tasks_total)
    return run_dir
