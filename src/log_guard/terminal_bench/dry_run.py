"""Preliminary dry-run loop — no Docker/Harbor; validates compress + artifacts."""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from log_guard.session import RESULTS_ROOT
from log_guard.terminal_bench.compress import compress_terminal_stdout
from log_guard.terminal_bench.constants import (
    ARCH_BASELINE,
    ARCH_V23,
    SMOKE_TASKS,
    TB_DATASET,
    TB_HYPOTHESES,
    TB_TOPIC,
)
from log_guard.terminal_bench.fixtures import fixture_stdout, steps_for_task
from log_guard.terminal_bench.harvest import _task_short_name
from log_guard.terminal_bench.models import TerminalBenchRunConfig, TrajectoryStep
from log_guard.terminal_bench.trajectory import append_trajectory_step


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def run_dry_task(
    *,
    architecture: str,
    task: str,
    run_dir: Path,
    preliminary: bool = True,
    parser_model: str | None = None,
) -> dict[str, Any]:
    """Simulate one TB task: mock bash steps → compress → trajectory.jsonl."""
    traj_path = run_dir / "intermediate" / _task_short_name(task) / "trajectory.jsonl"
    if traj_path.exists():
        traj_path.unlink()

    total_raw = 0
    total_compressed = 0
    distill_calls = 0
    routes: list[str] = []

    steps = steps_for_task(task)
    for i, (command, fixture_key) in enumerate(steps, start=1):
        raw = fixture_stdout(task, fixture_key)
        if architecture == ARCH_BASELINE:
            compressed = raw
            route = "passthrough"
            distill_called = False
            latency_ms = 0.0
        else:
            result = compress_terminal_stdout(
                raw,
                ARCH_V23,
                parser_model=parser_model,
                preliminary=preliminary,
                dry_run=True,
            )
            compressed = result.compressed
            route = result.route
            distill_called = result.distill_called
            latency_ms = result.latency_ms

        total_raw += len(raw)
        total_compressed += len(compressed)
        if distill_called:
            distill_calls += 1
        routes.append(route)

        append_trajectory_step(
            traj_path,
            TrajectoryStep(
                step=i,
                command=command,
                raw_stdout=raw,
                compressed_stdout=compressed,
                compression_route=route,
                distill_called=distill_called,
                compression_latency_ms=latency_ms,
                architecture=architecture,
            ),
        )
        logger.info(
            "{} step {} route={} raw={} comp={} distill={}",
            task,
            i,
            route,
            len(raw),
            len(compressed),
            distill_called,
        )

    ratio = round(total_compressed / total_raw, 4) if total_raw else 1.0
    return {
        "task": task,
        "steps": len(steps),
        "trajectory_path": str(traj_path.relative_to(run_dir)).replace("\\", "/"),
        "raw_chars_total": total_raw,
        "compressed_chars_total": total_compressed,
        "compression_ratio": ratio,
        "distill_calls": distill_calls,
        "routes": routes,
        "passed": None,
    }


def run_dry_suite(
    *,
    architectures: list[str] | None = None,
    tasks: list[str] | None = None,
    suite: str = "smoke",
    preliminary: bool = True,
    parser_model: str | None = None,
) -> list[Path]:
    """Run full preliminary dry suite; returns run_dir paths created."""
    archs = architectures or [ARCH_BASELINE, ARCH_V23]
    task_list = tasks or list(SMOKE_TASKS)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    created: list[Path] = []

    for architecture in archs:
        run_dir = RESULTS_ROOT / TB_TOPIC / suite / architecture / ts
        run_dir.mkdir(parents=True, exist_ok=True)

        config = TerminalBenchRunConfig(
            architecture=architecture,
            dataset=TB_DATASET,
            tasks=task_list,
            preliminary=preliminary,
            dry_run=True,
            parser_model=parser_model,
            hypotheses=TB_HYPOTHESES.get(architecture, []),
        )
        _write_json(run_dir / "config.json", config.model_dump())
        _write_json(
            run_dir / "manifest.json",
            {
                "mode": "dry_run",
                "python": sys.version,
                "platform": platform.platform(),
                "suite": suite,
                "timestamp": ts,
            },
        )

        per_task: list[dict[str, Any]] = []
        for task in task_list:
            per_task.append(
                run_dry_task(
                    architecture=architecture,
                    task=task,
                    run_dir=run_dir,
                    preliminary=preliminary,
                    parser_model=parser_model,
                )
            )

        agg_raw = sum(t["raw_chars_total"] for t in per_task)
        agg_comp = sum(t["compressed_chars_total"] for t in per_task)
        metrics: dict[str, Any] = {
            "eval_suite": f"terminal_bench_{suite}",
            "terminal_bench": {
                "dataset": TB_DATASET,
                "tasks": task_list,
                "mode": "dry_run",
                "tasks_total": len(task_list),
                "tasks_passed": None,
                "resolution_rate": None,
                "per_task": per_task,
            },
            "phases": {
                "compression": {
                    "intercepts": sum(t["steps"] for t in per_task),
                    "raw_chars_total": agg_raw,
                    "compressed_chars_total": agg_comp,
                    "compression_ratio": round(agg_comp / agg_raw, 4) if agg_raw else 1.0,
                    "distill_calls": sum(t["distill_calls"] for t in per_task),
                },
            },
            "hypotheses": config.hypotheses,
        }
        _write_json(run_dir / "metrics.json", metrics)
        logger.info("Dry-run complete: {}", run_dir)
        created.append(run_dir)

    return created
