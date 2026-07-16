"""Tests for pytest success summary."""

from __future__ import annotations

from log_guard.lg.pytest_summary import format_pytest_success, parse_pytest_pass_count


def test_parse_passed_count():
    out = "===== 5 passed in 0.12s ====="
    assert parse_pytest_pass_count(out) == 5


def test_format_success_with_n():
    out = "collected 3 items\n===== 3 passed in 0.01s ====="
    assert format_pytest_success(out) == "all 3 tests passed"
