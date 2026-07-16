"""Smoke tests for scripts/log_guard_usage_report.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from log_guard.lg.storage import save_run
from log_guard.lg.telemetry import log_invocation

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "log_guard_usage_report.py"


def _load_report_module():
    spec = importlib.util.spec_from_file_location("log_guard_usage_report", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_usage_report_writes_md(tmp_path, monkeypatch):
    report = _load_report_module()
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    monkeypatch.setattr(report, "REPORT_DIR", tmp_path / "reports")

    save_run(
        "r001",
        raw="x" * 1000,
        compressed="y" * 100,
        values={},
        meta={
            "cmd": "pytest tests/",
            "exit_code": 1,
            "track": "pytest_native",
            "distill_called": False,
            "experimental": False,
        },
    )
    save_run(
        "r002",
        raw="z" * 50,
        compressed="z" * 40,
        values={},
        meta={
            "cmd": "echo probe",
            "exit_code": 0,
            "track": "full_pipe",
            "distill_called": False,
            "experimental": True,
        },
    )
    log_invocation(
        subcommand="run",
        run_id="r001",
        track="pytest_native",
        cmd="pytest tests/",
        exit_code=1,
        raw_chars=1000,
        compressed_chars=100,
        latency_ms=12.5,
        experimental=False,
    )

    code = report.main(["--no-plots", "--no-phases"])
    assert code == 0
    outs = list((tmp_path / "reports").glob("log_guard_stats_*.md"))
    assert len(outs) == 1
    text = outs[0].read_text(encoding="utf-8")
    assert "LogGuard usage report" in text
    assert "compression efficiency" in text.lower()
    assert "pytest" in text
    assert "include_experimental=False" in text
    # Experimental run excluded from filtered metas count narrative
    assert "Filtered metas (this report) | 1 |" in text.replace("**", "")
