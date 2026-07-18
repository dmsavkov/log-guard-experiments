"""Tests for Terminal-Bench preliminary dry-run loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from log_guard.terminal_bench.compress import compress_terminal_stdout
from log_guard.terminal_bench.constants import ARCH_BASELINE, ARCH_V23, SMOKE_TASKS
from log_guard.terminal_bench.dry_run import run_dry_suite
from log_guard.terminal_bench.trajectory import read_trajectory


def test_baseline_passthrough():
    raw = "hello\nworld\n"
    result = compress_terminal_stdout(raw, ARCH_BASELINE, dry_run=True)
    assert result.compressed == raw
    assert result.route == "passthrough"
    assert not result.distill_called


def test_v23_short_route_skips_distill_dry_run():
    raw = "line\n" * 50
    result = compress_terminal_stdout(raw, ARCH_V23, preliminary=True, dry_run=True)
    assert result.route in ("very_short", "short")
    assert not result.distill_called
    assert len(result.compressed) <= len(raw) + 200


def test_v23_medium_route_marks_distill_dry_run():
    raw = ("WARN: something happened\n" * 200) + (
        "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    )
    result = compress_terminal_stdout(raw, ARCH_V23, preliminary=True, dry_run=True)
    assert result.route in ("very_short", "medium", "full", "short")
    assert result.phases.get("distill", {}).get("dry_run") is True or result.phases.get(
        "distill", {}
    ).get("skipped")


@pytest.mark.parametrize("architecture", [ARCH_BASELINE, ARCH_V23])
def test_dry_smoke_suite_writes_artifacts(architecture: str, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "log_guard.terminal_bench.dry_run.RESULTS_ROOT",
        tmp_path / "results",
    )
    run_dirs = run_dry_suite(
        architectures=[architecture],
        tasks=list(SMOKE_TASKS),
        suite="smoke_test",
        preliminary=True,
    )
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "config.json").is_file()

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["terminal_bench"]["tasks_total"] == 3
    assert metrics["phases"]["compression"]["intercepts"] >= 3

    for task in SMOKE_TASKS:
        short = task.split("/")[-1]
        traj = run_dir / "intermediate" / short / "trajectory.jsonl"
        assert traj.is_file(), task
        steps = read_trajectory(traj)
        assert len(steps) >= 1
        for step in steps:
            assert step.raw_stdout
            assert step.compressed_stdout is not None
            if architecture == ARCH_BASELINE:
                assert step.compressed_stdout == step.raw_stdout
            else:
                assert step.compression_route is not None


def test_dry_both_architectures():
    """Integration: full smoke dry loop for both architectures (uses real results/)."""
    from log_guard.terminal_bench.runner import run_terminal_bench

    run_dirs = run_terminal_bench(
        mode="smoke",
        architecture="both",
        preliminary=True,
        dry_run=True,
    )
    assert len(run_dirs) == 2
    for run_dir in run_dirs:
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["terminal_bench"]["mode"] == "dry_run"
        v23_dir = run_dir.name
        assert v23_dir  # timestamp present
