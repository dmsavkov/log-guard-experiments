"""Orchestrate Terminal-Bench runs (dry-run now; live Harbor later)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from log_guard.terminal_bench.constants import ARCH_BASELINE, ARCH_V23, CORE_TASKS, SMOKE_TASKS, TB_ARCHITECTURES
from log_guard.terminal_bench.dry_run import run_dry_suite
from log_guard.terminal_bench.live_harbor import run_live_harbor


def resolve_architectures(arch: str) -> list[str]:
    if arch == "both":
        return list(TB_ARCHITECTURES)
    if arch in TB_ARCHITECTURES:
        return [arch]
    raise ValueError(f"Unknown architecture {arch!r}; use baseline_gemini, v23_full_pipe_baseline_v3, or both")


def run_terminal_bench(
    *,
    mode: str = "smoke",
    architecture: str = "both",
    tasks: list[str] | None = None,
    preliminary: bool = True,
    dry_run: bool = True,
    n_concurrent: int = 1,
    k_attempts: int = 1,
    resume_job_dir: Path | None = None,
    parser_model: str | None = None,
    executor_model: str | None = None,
) -> list[Path]:
    """Entry point for scripts/run_terminal_bench.py."""
    archs = resolve_architectures(architecture)
    if tasks is not None:
        task_list = tasks
    elif mode == "smoke":
        task_list = list(SMOKE_TASKS)
    elif mode == "core":
        task_list = list(CORE_TASKS)
    else:
        task_list = None

    if dry_run:
        logger.info(
            "Terminal-Bench DRY RUN suite={} archs={} tasks={} preliminary={} parser_model={}",
            mode,
            archs,
            task_list,
            preliminary,
            parser_model,
        )
        return run_dry_suite(
            architectures=archs,
            tasks=task_list,
            suite=mode,
            preliminary=preliminary,
            parser_model=parser_model,
        )

    return _run_live_harbor(
        mode=mode,
        architectures=archs,
        tasks=task_list,
        preliminary=preliminary,
        n_concurrent=n_concurrent,
        k_attempts=k_attempts,
        resume_job_dir=resume_job_dir,
        parser_model=parser_model,
        executor_model=executor_model,
    )


def _run_live_harbor(
    *,
    mode: str,
    architectures: list[str],
    tasks: list[str] | None,
    preliminary: bool,
    n_concurrent: int,
    k_attempts: int,
    resume_job_dir: Path | None = None,
    parser_model: str | None = None,
    executor_model: str | None = None,
) -> list[Path]:
    """Live Harbor execution — requires Docker."""
    created: list[Path] = []
    for architecture in architectures:
        run_dir = run_live_harbor(
            suite=mode,
            architecture=architecture,
            tasks=tasks,
            preliminary=preliminary,
            n_concurrent=n_concurrent,
            k_attempts=k_attempts,
            resume_job_dir=resume_job_dir,
            parser_model=parser_model,
            model=executor_model or "gemini-3.1-flash-lite",
        )
        created.append(run_dir)
    return created
