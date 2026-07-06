"""Tier 5 — post-distill trace reinjection and value paste."""

from log_guard.experiments.post_distill_assembly import apply_trace_reinjection, assemble_output
from log_guard.preprocess.value_extract import ExtractedRecord


def _trace_rec(hid: str, telegraphic: str) -> ExtractedRecord:
    return ExtractedRecord(
        hash_id=hid,
        line_no=1,
        kind="trace",
        summary="",
        stored_value=telegraphic,
        original_len=len(telegraphic),
        top_keys=[],
    )


def test_trace_reinjection():
    text = "Failure at [T1] in module"
    recs = [_trace_rec("1", "pytest_failure: test_foo | > assert False")]
    out = apply_trace_reinjection(text, recs)
    assert "pytest_failure" not in out
    assert "[T1]" in out


def test_trace_placeholder_replaces_line():
    text = "[T1] AttributeError\nother line"
    recs = [_trace_rec("1", "[T1] AttributeError: 'version' @ __main__.py:9")]
    out = apply_trace_reinjection(text, recs)
    lines = out.splitlines()
    assert lines[0] == "[T1] AttributeError: 'version' @ __main__.py:9"
    assert lines[1] == "other line"
    assert out.count("AttributeError") == 1


def test_trace_no_false_match():
    text = "Version [T12] is not a trace placeholder"
    recs = [_trace_rec("1", "real trace")]
    out = apply_trace_reinjection(text, recs)
    assert "real trace" not in out


def test_value_paste():
    text = "### Block 1\nConfig [#1] loaded"
    records = [
        ExtractedRecord(
            hash_id="1",
            line_no=1,
            kind="kv",
            summary="",
            stored_value='{"lr": "0.001"}',
            original_len=10,
            top_keys=["lr"],
        )
    ]
    out = assemble_output(
        text,
        records=records,
        trace_records=[],
        paste_strategy="block_heading_params",
        total_lines=1,
        block_size=1,
        short_hash=True,
        pointer_format="bracket",
    )
    assert "Extracted Values" in out or "lr" in out


def test_value_paste_passthrough():
    text = "short log with [#2]"
    records = [
        ExtractedRecord(
            hash_id="2",
            line_no=1,
            kind="kv",
            summary="",
            stored_value='{"x": "1"}',
            original_len=5,
            top_keys=["x"],
        )
    ]
    out = assemble_output(
        text,
        records=records,
        trace_records=[],
        paste_strategy="minimal_keys",
        total_lines=1,
        block_size=0,
        short_hash=True,
        pointer_format="bracket",
    )
    assert "[#2]" in out
