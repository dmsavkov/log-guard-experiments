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
    ARCH_V23_ACTIVE_CLI,
    COMPRESSION_MODE_ACTIVE_CLI,
    SMOKE_TASKS,
    TB_DATASET,
    TB_HYPOTHESES,
    TB_TOPIC,
)
from log_guard.terminal_bench.active_cli import is_lg_invocation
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
    compression_mode: str = "passive",
) -> dict[str, Any]:
    """Simulate one TB task: mock bash steps → compress → trajectory.jsonl."""
    traj_path = run_dir / "intermediate" / _task_short_name(task) / "trajectory.jsonl"
    if traj_path.exists():
        traj_path.unlink()

    total_raw = 0
    total_compressed = 0
    distill_calls = 0
    lg_invocations = 0
    routes: list[str] = []

    active_cli = compression_mode == COMPRESSION_MODE_ACTIVE_CLI or architecture == ARCH_V23_ACTIVE_CLI
    steps = steps_for_task(task)
    for i, (command, fixture_key) in enumerate(steps, start=1):
        raw = fixture_stdout(task, fixture_key)
        lg_invoked = is_lg_invocation(command) if active_cli else False
        if lg_invoked:
            lg_invocations += 1

        if architecture == ARCH_BASELINE or active_cli:
            compressed = raw
            route = "active-cli-raw" if active_cli else "passthrough"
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
                compression_mode=compression_mode if active_cli else "passive",
                lg_invoked=lg_invoked,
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
    bash_steps = len(steps)
    return {
        "task": task,
        "steps": bash_steps,
        "lg_invocations": lg_invocations,
        "lg_invocation_rate": round(lg_invocations / bash_steps, 4) if bash_steps else 0.0,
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
    compression_mode: str = "passive",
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
            compression_mode=compression_mode,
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
                    compression_mode=compression_mode,
                )
            )

        agg_raw = sum(t["raw_chars_total"] for t in per_task)
        agg_comp = sum(t["compressed_chars_total"] for t in per_task)
        agg_lg = sum(t.get("lg_invocations", 0) for t in per_task)
        agg_steps = sum(t.get("steps", 0) for t in per_task)
        lg_rate = round(agg_lg / agg_steps, 4) if agg_steps else 0.0
        metrics: dict[str, Any] = {
            "eval_suite": f"terminal_bench_{suite}",
            "terminal_bench": {
                "dataset": TB_DATASET,
                "tasks": task_list,
                "mode": "dry_run",
                "compression_mode": compression_mode,
                "tasks_total": len(task_list),
                "tasks_passed": None,
                "resolution_rate": None,
                "lg_invocations": agg_lg,
                "bash_steps": agg_steps,
                "lg_invocation_rate": lg_rate,
                "per_task": per_task,
            },
            "phases": {
                "compression": {
                    "mode": compression_mode,
                    "intercepts": 0 if compression_mode == COMPRESSION_MODE_ACTIVE_CLI else agg_steps,
                    "raw_chars_total": agg_raw,
                    "compressed_chars_total": agg_comp,
                    "compression_ratio": round(agg_comp / agg_raw, 4) if agg_raw else 1.0,
                    "distill_calls": sum(t["distill_calls"] for t in per_task),
                },
            },
            "hypotheses": config.hypotheses,
        }
        if compression_mode == COMPRESSION_MODE_ACTIVE_CLI:
            metrics["phases"]["active_cli"] = {
                "lg_invocations": agg_lg,
                "bash_steps": agg_steps,
                "lg_invocation_rate": lg_rate,
            }
        _write_json(run_dir / "metrics.json", metrics)
        logger.info("Dry-run complete: {}", run_dir)
        created.append(run_dir)

    return created
