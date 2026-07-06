"""Tier 2 — ghost clustering lexical mask (J.4 scope)."""

from log_guard.preprocess.lexical_mask import mask_line_lexical


def test_ip_mask():
    out = mask_line_lexical("peer 192.168.1.1 connected", mask_ip=True)
    assert out and "<IP>" in out


def test_float_mask():
    out = mask_line_lexical("loss=0.1234 step=1", remove_all_numbers=False)
    assert out and "<NUM>" in out


def test_hex_mask():
    out = mask_line_lexical("ptr 0xdeadbeef", mask_ip=True)
    assert out and "<HEX>" in out


def test_java_gc_mask():
    from log_guard.preprocess.soft_clean_v22 import apply_soft_clean_v22

    lines = ["heap 4192451K->2384102K(4023456K)"]
    out, _ = apply_soft_clean_v22(lines, {})
    assert "<NUM>" in out[0]


def test_preserves_tags():
    line = "[#101] [T1] worker started"
    out = mask_line_lexical(line, ghost_cluster_strip=True, strip_progress=False)
    assert out
    assert "[#101]" in out
    assert "[T1]" in out


def test_preserves_progress_tag():
    line = "status [PROGRESS] ok"
    out = mask_line_lexical(line, ghost_cluster_strip=True, strip_progress=False)
    assert out and "[PROGRESS]" in out


def test_preserves_block_header():
    line = "### Block 1"
    out = mask_line_lexical(line, ghost_cluster_strip=True)
    assert out == "### Block 1"


def test_ghost_strips_punct():
    original = "foo@bar.com: baz!"
    masked = mask_line_lexical(original, ghost_cluster_strip=True, strip_punct=True)
    assert masked
    assert "@" not in masked and ":" not in masked
    assert original == "foo@bar.com: baz!"
