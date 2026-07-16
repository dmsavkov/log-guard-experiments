"""Experimental tagging + stats/history filtering."""

from __future__ import annotations

from log_guard.lg.history import format_history
from log_guard.lg.stats import compute_stats
from log_guard.lg.storage import load_meta, save_run
from log_guard.lg.telemetry import log_invocation, read_telemetry, resolve_experimental


def test_resolve_experimental_cli_and_env(monkeypatch):
    monkeypatch.delenv("LOGGUARD_EXPERIMENTAL", raising=False)
    assert resolve_experimental(False) is False
    assert resolve_experimental(True) is True
    monkeypatch.setenv("LOGGUARD_EXPERIMENTAL", "1")
    assert resolve_experimental(False) is True
    monkeypatch.setenv("LOGGUARD_EXPERIMENTAL", "yes")
    assert resolve_experimental(False) is True
    monkeypatch.setenv("LOGGUARD_EXPERIMENTAL", "0")
    assert resolve_experimental(False) is False


def test_stats_and_history_exclude_experimental(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    save_run(
        "aa01",
        raw="x" * 100,
        compressed="y" * 40,
        values={},
        meta={"cmd": "echo prod", "experimental": False},
    )
    save_run(
        "bb02",
        raw="x" * 200,
        compressed="y" * 20,
        values={},
        meta={"cmd": "echo probe", "experimental": True},
    )
    stats = compute_stats()
    assert stats["total_runs"] == 1
    assert stats["raw_chars"] == 100
    stats_all = compute_stats(include_experimental=True)
    assert stats_all["total_runs"] == 2

    hist = format_history(limit=10)
    assert "aa01" in hist
    assert "bb02" not in hist
    hist_all = format_history(limit=10, include_experimental=True)
    assert "bb02" in hist_all


def test_telemetry_records_experimental(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    log_invocation(subcommand="stats", latency_ms=1.0, experimental=True)
    rows = read_telemetry()
    assert rows[0]["experimental"] is True


def test_save_run_persists_experimental(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    save_run(
        "cc03",
        raw="a",
        compressed="b",
        values={},
        meta={"cmd": "echo x", "experimental": True},
    )
    meta = load_meta("cc03")
    assert meta["experimental"] is True
