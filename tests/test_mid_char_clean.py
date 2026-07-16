"""Mid-session char clean (v0.22 Phase 2)."""

from log_guard.preprocess.mid_char_clean import mid_char_clean_lines


def test_orphan_lines_not_dropped():
    lines = ["  },  ", "keep me", "  ]  "]
    out, stats = mid_char_clean_lines(
        lines, {"v22_mid_orphan_lines": True}, post_extract=True
    )
    assert len(out) == 3
    assert stats["orphan_lines_dropped"] == 0


def test_orphan_disabled_by_default():
    lines = ["  },  ", "keep me"]
    out, stats = mid_char_clean_lines(lines, {"v22_mid_shrapnel_orphans": False})
    assert len(out) == 2
    assert "keep me" in out
    assert stats["orphan_lines_dropped"] == 0


def test_brackets_stripped_not_dropped():
    lines = ["cidr_blocks = [", '  "0.0.0.0/0",', "]", "keep"]
    out, stats = mid_char_clean_lines(lines, {}, post_extract=True)
    assert len(out) == 4
    assert "[" not in "".join(out)
    assert "keep" in out
    assert stats["orphan_chars_stripped"] >= 2


def test_rle_multiplier_preserved():
    lines = ["[x12] some template line"]
    out, _ = mid_char_clean_lines(lines, {}, post_extract=True)
    assert "[x12]" in out[0]


def test_slug_markers_preserved_post_extract():
    lines = ["Params: [#12] @foo $bar"]
    out, _ = mid_char_clean_lines(lines, {}, post_extract=True)
    assert "[#12]" in out[0]
    assert "@foo" in out[0]


def test_mid_disabled_passthrough():
    lines = ["  },  ", "x"]
    out, stats = mid_char_clean_lines(lines, {"v22_mid_enabled": False})
    assert out == lines
    assert stats["orphan_lines_dropped"] == 0
