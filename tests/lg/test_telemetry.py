"""Telemetry logging tests."""

from __future__ import annotations

from log_guard.lg.telemetry import log_invocation, read_telemetry


def test_telemetry_append(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    log_invocation(subcommand="stats", latency_ms=1.5)
    rows = read_telemetry()
    assert len(rows) == 1
    assert rows[0]["subcommand"] == "stats"
