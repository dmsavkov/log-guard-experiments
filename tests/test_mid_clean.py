"""Tier 2 — mid clean (bracket strip, no line drops)."""

from log_guard.preprocess.mid_char_clean import mid_char_clean_lines


def test_brackets_stripped_from_line():
    lines = ["data", "          }          ", "next"]
    out, _ = mid_char_clean_lines(lines, {}, post_extract=True)
    assert len(out) == 3
    assert "}" not in out[1]


def test_orphan_with_content():
    lines = ["result: {ok}"]
    out, _ = mid_char_clean_lines(lines, {}, post_extract=True)
    assert "ok" in out[0]
    assert "{" not in out[0]


def test_no_line_drops():
    lines = ["  ]  ", "sparse"]
    out, stats = mid_char_clean_lines(lines, {}, post_extract=True)
    assert len(out) == 2
    assert stats["orphan_lines_dropped"] == 0


def test_residual_ascii_art():
    lines = ["████████", "keep"]
    out, _ = mid_char_clean_lines(lines, {}, post_extract=True)
    joined = "\n".join(out)
    assert "keep" in joined
    assert "█" not in joined
