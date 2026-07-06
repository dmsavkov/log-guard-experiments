"""Tests for v0.19 stack trace extraction."""

from __future__ import annotations

from pathlib import Path

from log_guard.preprocess.stacktrace_extract import (
    extract_stacktraces,
    parse_trace_block,
    truncate_warning_lines,
)
from log_guard.preprocess.stacktrace_lexical import mask_stacktrace_line

_DATA = Path(__file__).resolve().parents[1] / "data" / "eval_1" / "raw" / "stacktraces.txt"


def _section_lines(n: int) -> list[str]:
    raw = _DATA.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == f"=== Stack Trace {n} ===")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("=== Stack Trace ")),
        len(lines),
    )
    return lines[start:end]


def test_parse_trace1_attribute_error():
    blob = "\n".join(_section_lines(1)[1:])
    block = parse_trace_block(blob, trace_no=1)
    assert block.exceptions
    exc = block.exceptions[-1]
    assert exc.error_type == "AttributeError"
    assert "version" in exc.message
    assert len(exc.frames) >= 5


def test_parse_single_line_trace2():
    blob = "\n".join(_section_lines(2)[1:])
    block = parse_trace_block(blob, trace_no=2)
    assert block.exceptions[-1].error_type == "SyntaxError"
    assert block.exceptions[-1].frames


def test_type_message_mode():
    section = _section_lines(1)
    out, stats = extract_stacktraces(section, mode="type_message", truncate_warnings=False)
    joined = "\n".join(out)
    assert "ERR AttributeError" in joined
    assert stats.traces_parsed >= 1


def test_sentry_mode_collapses_frames():
    section = _section_lines(1)
    out, _ = extract_stacktraces(section, mode="sentry", truncate_warnings=False)
    joined = "\n".join(out)
    assert "framework frames hidden" in joined


def test_schema_det_mode_outputs_json():
    section = _section_lines(4)
    out, stats = extract_stacktraces(section, mode="schema_det", truncate_warnings=False)
    payload = "\n".join(out)
    assert "=== Stack Trace" not in payload
    assert '"error_type"' in payload
    assert "DatabaseError" in payload
    assert stats.traces_parsed >= 1


def test_section_headers_stripped():
    section = _section_lines(1)
    out, _ = extract_stacktraces(section, mode="type_message", truncate_warnings=False)
    assert not any("=== Stack Trace" in ln for ln in out)


def test_schema_telegraphic_format():
    section = _section_lines(1)
    out, stats = extract_stacktraces(section, mode="schema_det_telegraphic", truncate_warnings=False)
    joined = "\n".join(out)
    assert "[T1]" in joined
    assert "AttributeError" in joined
    assert "@" not in joined
    assert stats.traces_parsed >= 1
    assert len(stats.records) == 1
    assert "AttributeError" in stats.records[0].stored_value


def test_schema_table_format():
    section = _section_lines(4)
    out, stats = extract_stacktraces(section, mode="schema_det_table", truncate_warnings=False)
    joined = "\n".join(out)
    assert "| ID | Type |" in joined
    assert "|---|" in joined
    assert stats.traces_parsed >= 1


def test_schema_tuple_format():
    section = _section_lines(2)
    out, _ = extract_stacktraces(section, mode="schema_det_tuple", truncate_warnings=False)
    joined = "\n".join(out)
    assert joined.startswith("T2(")
    assert "SyntaxError" in joined


def test_extended_patterns_mode():
    section = _section_lines(2)
    out, stats = extract_stacktraces(
        section,
        mode="type_message",
        extended_patterns=True,
        truncate_warnings=False,
    )
    joined = "\n".join(out)
    assert "SyntaxError" in joined or "invalid syntax" in joined
    assert stats.traces_parsed >= 1


def test_hash_trace_creates_record():
    section = _section_lines(3)
    out, stats = extract_stacktraces(
        section, mode="hash_trace", hash_pointer=True, truncate_warnings=False
    )
    assert "[HASH_" in "\n".join(out)
    assert len(stats.records) == 1
    assert "IndexError" in stats.records[0].stored_value or "deque" in stats.records[0].stored_value


def test_truncate_warnings():
    lines = [
        "[INFO] module - WARNING - "
        "this is an extremely long warning message that definitely exceeds sixty characters"
    ]
    out, n = truncate_warning_lines(lines, max_len=60)
    assert n == 1
    assert len(out[0]) <= 60


def test_stack_lexical_masks_line_numbers():
    line = '  File "/tmp/pytest-runner/foo/bar.py", line 402, in run at 0x7fa8b9'
    masked = mask_stacktrace_line(line)
    assert "<LNUM>" in masked
    assert "<MEM>" in masked
    assert "<DIR>" in masked


def test_full_file_extraction_count():
    raw = _DATA.read_text(encoding="utf-8", errors="ignore")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    out, stats = extract_stacktraces(lines, mode="type_message")
    assert stats.sections_in == 50
    assert stats.traces_parsed >= 45
