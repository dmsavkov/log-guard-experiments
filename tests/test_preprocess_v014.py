"""Tests for v0.14 preprocess modules."""

from log_guard.preprocess.line_len_filter import filter_long_lines
from log_guard.preprocess.pattern_rules import line_matches_patterns, load_pattern_terms
from log_guard.preprocess.twopass_anomaly import merge_twopass_anomalies


def test_load_pattern_terms_non_empty():
    terms = load_pattern_terms()
    assert len(terms) > 10
    assert "RuntimeError" in terms


def test_line_matches_patterns():
    assert line_matches_patterns("CUDA out of memory during forward", ["CUDA out of memory"])
    assert not line_matches_patterns("normal info line", ["RuntimeError"])


def test_filter_long_lines():
    lines = ["short", "x" * 600, "ok"]
    out, stats = filter_long_lines(lines, max_len=500)
    assert stats.dropped_long == 1
    assert len(out) == 2


def test_twopass_merge_dedups():
    raw = ["Traceback (most recent call last):", "RuntimeError: disk full"]
    filtered = ["Traceback (most recent call last):", "pass_rate=0.5 result"]
    merged, stats = merge_twopass_anomalies(raw, filtered, normalize_signatures=False)
    assert stats.duplicates_dropped >= 1
    assert any("pass_rate" in ln for ln in merged)
