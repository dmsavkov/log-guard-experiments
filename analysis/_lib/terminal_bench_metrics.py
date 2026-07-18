"""Terminal-Bench metrics for analysis/leaderboard integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def terminal_bench_row(
    *,
    topic: str,
    experiment: str,
    run_timestamp: str,
    run_dir: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    last_updated: str | None = None,
) -> dict[str, Any]:
    """Leaderboard row for terminal_bench runs (no offline judge required)."""
    tb = metrics.get("terminal_bench") if isinstance(metrics.get("terminal_bench"), dict) else {}
    phases = metrics.get("phases") if isinstance(metrics.get("phases"), dict) else {}
    comp = phases.get("compression") if isinstance(phases.get("compression"), dict) else {}

    resolution = tb.get("resolution_rate")
    tasks_passed = tb.get("tasks_passed")
    tasks_total = tb.get("tasks_total")

    row: dict[str, Any] = {
        "topic": topic,
        "experiment": experiment,
        "run_timestamp": run_timestamp,
        "run_dir": run_dir,
        "last_updated": last_updated,
        "eval_suite": metrics.get("eval_suite"),
        "dataset": tb.get("dataset"),
        "tb_resolution_rate": resolution,
        "tb_tasks_passed": tasks_passed,
        "tb_tasks_total": tasks_total,
        "tb_mode": tb.get("mode"),
        "log_input_chars": comp.get("raw_chars_total"),
        "distilled_chars": comp.get("compressed_chars_total"),
        "filter_compression_ratio": comp.get("compression_ratio"),
        "executor_model": config.get("model"),
        "executor_backend": "google",
        "preliminary": config.get("preliminary"),
        "compression_mode": tb.get("compression_mode") or config.get("compression_mode"),
        "lg_invocation_rate": tb.get("lg_invocation_rate"),
    }
    return row


def is_terminal_bench_run(metrics: dict[str, Any]) -> bool:
    return isinstance(metrics.get("terminal_bench"), dict)
