"""Pytest failure path through lg executor (dry-run, no API)."""

from __future__ import annotations

import pytest

from log_guard.lg.executor import execute_run
from log_guard.lg.runner import RunResult


def _failures_output() -> str:
    return """============================= test session starts ==============================
collected 2 items

tests/data/lg_failures/test_lg_failures.py FF

================================== FAILURES ===================================
_ test_fail_one _

    def test_fail_one():
>       assert 1 == 2, "deliberate failure one"
E       AssertionError: deliberate failure one

tests/data/lg_failures/test_lg_failures.py:7: AssertionError
=========================== short test summary info ===========================
FAILED tests/data/lg_failures/test_lg_failures.py::test_fail_one - AssertionError
============================== 1 failed in 0.01s ==============================
"""


def test_pytest_failure_telegraphic(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    raw = _failures_output()

    def _fake_run(argv, **kwargs):
        return RunResult(stdout=raw, stderr="", exit_code=1)

    monkeypatch.setattr("log_guard.lg.executor.run_exec", _fake_run)
    result = execute_run(
        command="pytest tests/data/lg_failures/",
        argv=["pytest", "tests/data/lg_failures/"],
        shell_mode=False,
        dry_run=True,
    )
    assert result.track == "pytest_native"
    assert "test_fail_one" in result.body
    assert "AssertionError" in result.body
    assert "[full log" in result.body
    run_dir = tmp_path / result.run_id
    assert (run_dir / "raw.txt").is_file()


def test_pytest_success_compact(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    raw = "===== 3 passed in 0.01s =====\n"

    def _fake_run(argv, **kwargs):
        return RunResult(stdout=raw, stderr="", exit_code=0)

    monkeypatch.setattr("log_guard.lg.executor.run_exec", _fake_run)
    result = execute_run(
        command="pytest tests/",
        argv=["pytest", "tests/"],
        shell_mode=False,
        dry_run=True,
    )
    assert "all 3 tests passed" in result.body
    assert "[LogGuard:" not in result.body
    # Short success message — no raw hint unless savings threshold met
    assert "[full log" not in result.body


def test_rtk_track_single_spawn(tmp_path, monkeypatch):
    """RTK path must not call native run_exec before rtk."""
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    calls: list[str] = []

    def _fake_exec(argv, **kwargs):
        calls.append("exec")
        return RunResult(stdout="native\n", stderr="", exit_code=0)

    from log_guard.lg.rtk_adapter import RtkRunResult

    def _fake_rtk(argv, *, run_dir, **kwargs):
        calls.append("rtk")
        from pathlib import Path as P

        rd = P(run_dir)
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "raw.txt").write_text("rtk raw\n", encoding="utf-8")
        return RtkRunResult(
            stdout="rtk filtered\n",
            stderr="",
            exit_code=0,
            used_rtk=True,
            raw_path=rd / "raw.txt",
        )

    monkeypatch.setattr("log_guard.lg.executor.run_exec", _fake_exec)
    monkeypatch.setattr("log_guard.lg.executor.find_rtk_binary", lambda: __import__("pathlib").Path("rtk"))
    monkeypatch.setattr("log_guard.lg.executor.run_via_rtk", _fake_rtk)

    result = execute_run(
        command="git status",
        argv=["git", "status"],
        shell_mode=False,
        dry_run=True,
    )
    assert calls == ["rtk"]
    assert result.track == "rtk_lossless"
