"""Tier 7 — pipeline v2/v3 routing and snapshots."""

from pathlib import Path

from experiments.registry import EXPERIMENTS
from log_guard.experiments.compression_v022 import run_compression_v022
from log_guard.experiments.compression_v023 import run_compression_v023
from log_guard.preprocess.pipe_config import (
    V23_VERY_SHORT_MAX,
    PipeRoute,
    allows_value_extract,
    route_v23,
)


def test_very_short_skips_drain():
    assert route_v23(V23_VERY_SHORT_MAX - 1) is PipeRoute.VERY_SHORT


def test_short_gets_drain():
    assert route_v23(2000) is PipeRoute.SHORT
    assert allows_value_extract(PipeRoute.SHORT) is False


def test_long_gets_llm():
    from log_guard.preprocess.pipe_config import allows_llm

    assert allows_llm(PipeRoute.MEDIUM) is True


def test_very_long_gets_kv():
    assert route_v23(12_000) is PipeRoute.FULL
    assert allows_value_extract(PipeRoute.FULL) is True


def test_judge_always_runs():
    cfg = {**EXPERIMENTS["v21_full_pipe_baseline_v2"], "eval_id": "aws_security_synth", "force_ghost_all": True}
    session = run_compression_v022("v21_full_pipe_baseline_v2", cfg, preliminary=True, dry_run=True)
    assert "judge" in session.metrics["phases"]


def test_snapshot_files_exist():
    cfg = {**EXPERIMENTS["v21_full_pipe_baseline_v2"], "eval_id": "cicd_docker_pytest_synth"}
    session = run_compression_v022("v21_full_pipe_baseline_v2", cfg, preliminary=True, dry_run=True)
    inter = Path(session.run_dir) / "intermediate"
    assert (inter / "01_soft_clean.txt").is_file()
    assert (inter / "03_stacktrace.txt").is_file()
    assert (inter / "06_ghost_timeline.txt").is_file()


def test_v23_route_after_trace():
    cfg = {**EXPERIMENTS["v23_full_pipe_baseline_v3"], "eval_id": "tiny_trace_synth"}
    session = run_compression_v023("v23_full_pipe_baseline_v3", cfg, preliminary=True, dry_run=True)
    route_phase = session.metrics["phases"]["length_route"]
    assert "chars_after_trace" in route_phase
