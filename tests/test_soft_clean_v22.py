"""Soft clean v0.22 smoke tests."""

from log_guard.preprocess.soft_clean_v22 import apply_soft_clean_v22


def test_truncates_long_base64_blob():
    blob = "A" * 250
    lines = [f"data={blob}"]
    out, stats = apply_soft_clean_v22(lines, {"v22_clean_base64": True, "v22_clean_ansi": False})
    assert "[LONG_BLOB]" in out[0]
    assert stats["base64_truncated"] == 1


def test_prefix_toggle_skips_temporal():
    line = "2026-01-01 12:00:00 | INFO | module:fn:1 - hello"
    out_off, _ = apply_soft_clean_v22(
        [line],
        {
            "v22_clean_prefix": False,
            "v22_clean_ansi": False,
            "v22_clean_progress": False,
            "v22_clean_paths": False,
            "v22_clean_base64": False,
            "v22_clean_whitespace": False,
            "v22_clean_entropy": False,
        },
    )
    assert "INFO" in out_off[0]
