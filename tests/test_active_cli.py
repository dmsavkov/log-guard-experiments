"""Tests for Terminal-Bench active-cli helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from log_guard.terminal_bench.active_cli import (
    COMPRESSION_MODE_ACTIVE_CLI,
    build_active_cli_user_message,
    build_release_wheel,
    is_lg_invocation,
    load_cursorrules_for_tb,
    merge_logguard_tree,
    parse_logguard_run_id,
    summarize_logguard_home,
)
from log_guard.terminal_bench.constants import ARCH_V23_ACTIVE_CLI
from log_guard.terminal_bench.dry_run import run_dry_suite


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("uv run lg run python script.py", True),
        ("lg read /tmp/out.log", True),
        ("python script.py", False),
        ("cat file.txt", False),
        ("uv run lg history -n 5", True),
    ],
)
def test_is_lg_invocation(command: str, expected: bool) -> None:
    assert is_lg_invocation(command) is expected


def test_load_cursorrules_for_tb_includes_overlay() -> None:
    text = load_cursorrules_for_tb()
    assert "uv run lg run" in text
    assert "Terminal-Bench container" in text


def test_build_active_cli_user_message_prepends_mandatory_block() -> None:
    msg = build_active_cli_user_message("Do the thing.", force_lg=False)
    assert "LogGuard active-cli (MANDATORY)" in msg
    assert "lg run --" in msg
    assert "Do the thing." in msg


def test_build_active_cli_user_message_force_lg() -> None:
    msg = build_active_cli_user_message("Do the thing.", force_lg=True)
    assert "STRESS MODE" in msg


def test_build_release_wheel_produces_file() -> None:
    wheel = build_release_wheel()
    assert wheel.is_file()
    assert wheel.suffix == ".whl"


def test_merge_logguard_tree_copies_runs_and_telemetry(tmp_path: Path) -> None:
    source = tmp_path / "container"
    run_id = "a1b2"
    run_dir = source / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({"id": run_id}), encoding="utf-8")
    (source / "telemetry.jsonl").write_text(
        json.dumps({"timestamp": "t1", "subcommand": "run", "run_id": "a1b2"}) + "\n",
        encoding="utf-8",
    )

    host = tmp_path / "host"
    summary = merge_logguard_tree(source_root=source, host_home=host, telemetry_mode=COMPRESSION_MODE_ACTIVE_CLI)
    assert summary["runs_copied"] == 1
    assert summary["telemetry_appended"] == 1
    assert (host / run_id / "meta.json").is_file()
    telemetry = (host / "telemetry.jsonl").read_text(encoding="utf-8")
    assert '"mode": "active-cli"' in telemetry


def test_dry_active_cli_suite_metrics(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("log_guard.terminal_bench.dry_run.RESULTS_ROOT", tmp_path / "results")
    run_dirs = run_dry_suite(
        architectures=[ARCH_V23_ACTIVE_CLI],
        suite="smoke_active_cli",
        preliminary=True,
        compression_mode=COMPRESSION_MODE_ACTIVE_CLI,
    )
    metrics = json.loads((run_dirs[0] / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["terminal_bench"]["compression_mode"] == COMPRESSION_MODE_ACTIVE_CLI
    assert metrics["phases"]["compression"]["intercepts"] == 0
    assert "active_cli" in metrics["phases"]
    assert metrics["phases"]["active_cli"]["lg_invocation_rate"] >= 0.0


def test_parse_logguard_run_id() -> None:
    assert parse_logguard_run_id("[LogGuard:7643]\nhello") == "7643"
    assert parse_logguard_run_id("no header") is None


def test_summarize_logguard_home_true_compression(tmp_path: Path) -> None:
    """Active-cli metrics must use meta.json sizes, not agent-visible stdout."""
    run_a = tmp_path / "aaaa"
    run_a.mkdir()
    (run_a / "meta.json").write_text(
        json.dumps(
            {
                "id": "aaaa",
                "raw_chars": 1000,
                "compressed_chars": 200,
                "compression_ratio": 0.2,
                "distill_called": False,
                "route": "very_short",
            }
        ),
        encoding="utf-8",
    )
    run_b = tmp_path / "bbbb"
    run_b.mkdir()
    (run_b / "meta.json").write_text(
        json.dumps(
            {
                "id": "bbbb",
                "raw_chars": 500,
                "compressed_chars": 500,
                "compression_ratio": 1.0,
                "distill_called": True,
                "route": "passthrough",
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_logguard_home(tmp_path)
    assert summary["runs"] == 2
    assert summary["raw_chars_total"] == 1500
    assert summary["compressed_chars_total"] == 700
    assert summary["compression_ratio"] == round(700 / 1500, 4)
    assert summary["distill_calls"] == 1
    assert 0.2 in summary["step_ratios"]


def test_harvest_active_cli_uses_logguard_meta_not_trajectory_lens(tmp_path, monkeypatch) -> None:
    """Regression: trajectory raw==compressed must not force metrics ratio=1.0."""
    from log_guard.terminal_bench.harvest import harvest_harbor_job

    monkeypatch.setattr(
        "log_guard.terminal_bench.harvest.RESULTS_ROOT",
        tmp_path / "results",
    )
    monkeypatch.setattr(
        "log_guard.terminal_bench.active_cli.host_logguard_home",
        lambda: tmp_path / "host_lg",
    )

    job = tmp_path / "job"
    trial = job / "build-cython-ext__abc123"
    agent = trial / "agent"
    lg_home = agent / "logguard_home" / "7643"
    lg_home.mkdir(parents=True)
    (lg_home / "meta.json").write_text(
        json.dumps(
            {
                "id": "7643",
                "raw_chars": 1669,
                "compressed_chars": 355,
                "compression_ratio": 0.2127,
                "distill_called": False,
                "route": "very_short",
            }
        ),
        encoding="utf-8",
    )
    traj = agent / "trajectory.jsonl"
    # Agent-visible stdout already compressed → equal lengths (the bug case).
    traj.write_text(
        json.dumps(
            {
                "step": 1,
                "command": "lg run -- pip install x",
                "raw_stdout": "[LogGuard:7643]\nshort",
                "compressed_stdout": "[LogGuard:7643]\nshort",
                "compression_route": "active-cli-raw",
                "distill_called": False,
                "raw_chars": 24,
                "compressed_chars": 24,
                "architecture": "v23_active_cli_baseline_v3",
                "compression_mode": "active-cli",
                "lg_invoked": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (trial / "result.json").write_text(
        json.dumps({"verifier_result": {"rewards": {"reward": 0.0}}}),
        encoding="utf-8",
    )

    run_dir = harvest_harbor_job(
        job_dir=job,
        architecture="v23_active_cli_baseline_v3",
        suite="smoke_test",
        tasks=["terminal-bench/build-cython-ext"],
        preliminary=True,
        live=True,
        compression_mode=COMPRESSION_MODE_ACTIVE_CLI,
        run_timestamp="20260101T000000Z",
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    tb = metrics["terminal_bench"]
    assert tb["lg_invocation_rate"] == 1.0
    assert tb["per_task"][0]["raw_chars_total"] == 1669
    assert tb["per_task"][0]["compressed_chars_total"] == 355
    assert tb["per_task"][0]["compression_ratio"] == round(355 / 1669, 4)
    assert metrics["phases"]["compression"]["compression_ratio"] < 1.0
