"""Tests for structured warning extraction."""

from __future__ import annotations

from log_guard.lg.warning_handling import extract_warnings


def test_file_line_warning_grouped():
    lines = [
        "setup.py:1: UserWarning: No module named 'setuptools'",
        "setup.py:1: UserWarning: No module named 'setuptools'",
        "ok line",
    ]
    out, stats = extract_warnings(lines)
    assert stats.warnings_found == 2
    assert stats.warnings_grouped == 1
    assert any("[x2]" in ln for ln in out)
    assert "setup.py:1" in out[-1]
    assert "ok line" in out


def test_logging_warning():
    lines = ["WARNING:root:something bad happened"]
    out, stats = extract_warnings(lines)
    assert stats.warnings_found == 1
    assert any("WARNING" in ln for ln in out)
