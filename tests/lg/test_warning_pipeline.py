"""Verify lg production config enables structured warning extraction."""

from __future__ import annotations

from log_guard.lg.v23_config import build_v23_full_pipe_baseline_v3_cfg
from log_guard.lg.warning_handling import extract_warnings


def test_lg_config_enables_warning_extract():
    cfg = build_v23_full_pipe_baseline_v3_cfg()
    assert cfg.get("warning_extract") is True
    assert cfg.get("skip_warning_extract") is False


def test_warning_extract_groups_lines():
    lines = ["setup.py:1: UserWarning: boom", "ok"]
    out, stats = extract_warnings(lines)
    assert stats.warnings_grouped == 1
    assert "ok" in out
