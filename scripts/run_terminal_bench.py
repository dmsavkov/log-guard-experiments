"""CLI for Terminal-Bench evaluation (preliminary dry-run first)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from log_guard.terminal_bench.constants import (
    ACTIVE_CLI_SMOKE_TASKS,
    COMPRESSION_MODE_ACTIVE_CLI,
    CORE_TASKS,
    SMOKE_TASKS,
)
from log_guard.terminal_bench.runner import run_terminal_bench


def main() -> None:
    parser = argparse.ArgumentParser(description="LogGuard Terminal-Bench evaluation")
    parser.add_argument(
        "mode",
        nargs="?",
        default="smoke",
        choices=["smoke", "core"],
        help="Run preset (default: smoke = 3-task matrix, core = all 24 tasks)",
    )
    parser.add_argument(
        "--arch",
        default="both",
        help="baseline_gemini | v23_full_pipe_baseline_v3 | v23_active_cli_baseline_v3 | both",
    )
    parser.add_argument(
        "--tasks",
        default="",
        help="Comma-separated task names (default: smoke preset)",
    )
    parser.add_argument(
        "--preliminary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preliminary mode (3 retries inner distill; default on)",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mock trajectory loop without Docker/Harbor (default: live)",
    )
    parser.add_argument("-n", "--n-concurrent", type=int, default=1)
    parser.add_argument("-k", "--k-attempts", type=int, default=1)
    parser.add_argument(
        "--resume-job-dir",
        type=Path,
        default=None,
        help="Resume an in-progress Harbor job directory",
    )
    parser.add_argument(
        "--executor-model",
        default="gemini-3.1-flash-lite",
        help="Gemini model for the terminal agent (default: gemini-3.1-flash-lite)",
    )
    parser.add_argument(
        "--parser-model",
        default="gemini-3.1-flash-lite",
        help="Model for inner distill/parser compression (default: gemini-3.1-flash-lite for v23)",
    )
    parser.add_argument(
        "--compression-mode",
        default="passive",
        choices=["passive", "active-cli"],
        help="passive: intercept stdout in agent loop; active-cli: install lg wheel + .cursorrules in container",
    )
    parser.add_argument(
        "--force-lg",
        action="store_true",
        help="active-cli stress: prepend strict instructions requiring lg run for every command",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=30,
        help="Max iterations for the agent",
    )
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    if tasks is None:
        if args.mode == "smoke":
            if args.compression_mode == COMPRESSION_MODE_ACTIVE_CLI:
                tasks = list(ACTIVE_CLI_SMOKE_TASKS)
                logger.info(
                    "active-cli smoke uses {} (passive smoke has {} tasks; "
                    "write-compressor/regex-log images lack python3)",
                    tasks,
                    len(SMOKE_TASKS),
                )
            else:
                tasks = list(SMOKE_TASKS)
        elif args.mode == "core":
            tasks = list(CORE_TASKS)

    run_dirs = run_terminal_bench(
        mode=args.mode,
        architecture=args.arch,
        tasks=tasks,
        preliminary=args.preliminary,
        dry_run=args.dry_run,
        n_concurrent=args.n_concurrent,
        k_attempts=args.k_attempts,
        resume_job_dir=args.resume_job_dir,
        parser_model=args.parser_model,
        executor_model=args.executor_model,
        compression_mode=args.compression_mode,
        force_lg=args.force_lg,
        max_steps=args.max_steps,
    )
    for d in run_dirs:
        logger.info("Artifacts: {}", d)
    print(f"OK — {len(run_dirs)} run(s) under results/terminal_bench/")


if __name__ == "__main__":
    main()
