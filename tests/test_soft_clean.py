"""Tier 2 — soft clean (pure string in → out)."""

from log_guard.preprocess.char_clean import collapse_progress_blocks, is_progress_line
from log_guard.preprocess.path_prune import prune_line
from log_guard.preprocess.soft_clean_v22 import apply_soft_clean_v22
from log_guard.preprocess.temporal_strip import strip_temporal_line


def _soft(lines: list[str]) -> list[str]:
    out, _ = apply_soft_clean_v22(lines, {})
    return out


def test_loguru_prefix():
    line = "mymodule:myfunc:42 - Saved"
    assert strip_temporal_line(line) == "Saved"


def test_loguru_with_timestamp():
    line = "2026-01-01 12:00:00 | INFO | module:func:42 - Hello"
    assert strip_temporal_line(line) == "Hello"


def test_progress_collapse():
    lines = [
        "100%|██████████| 10/10 [00:01<00:00, 9.00it/s]",
        "Generating train split: 100%",
        "next line",
    ]
    out, _ = collapse_progress_blocks(lines)
    assert out == ["[PROGRESS]", "next line"]


def test_progress_single_line():
    lines = ["Map:  50%|████     | 5/10 [00:01<00:01, 4.00it/s]"]
    out, _ = collapse_progress_blocks(lines)
    assert out == ["[PROGRESS]"]


def test_path_truncation():
    line = "code_input: /kaggle/input/foo/bar/bitext.json"
    out, changed = prune_line(line)
    assert changed
    assert ".../bitext.json" in out


def test_path_short_preserved():
    line = "config: ./config.yaml"
    out, changed = prune_line(line)
    assert not changed or "./config.yaml" in out


def test_ascii_art_unsloth():
    lines = ["==((====))==", "Unsloth 2026.6.9", "==((====))=="]
    out = _soft(lines)
    assert any("Unsloth 2026.6.9" in ln for ln in out)
    assert not any("==((====))==" in ln for ln in out)


def test_divider_strip():
    lines = ["━━━━━━━━━━━━━━━━━━━━"]
    out = _soft(lines)
    assert all(not ln.strip() or "━" not in ln for ln in out)


def test_decorative_collapse():
    lines = ["========= ERROR ========="]
    out = _soft(lines)
    assert any("= ERROR =" in ln or "ERROR" in ln for ln in out)


def test_dash_flag_preserved():
    lines = ["pip install -r requirements.txt"]
    out = _soft(lines)
    assert "-r" in out[0]


def test_diff_header_preserved():
    lines = ["--- a/file.py"]
    out = _soft(lines)
    assert out[0].startswith("--- a/")


def test_box_drawing_strip():
    lines = ["┌── src/", "└── tests/"]
    out = _soft(lines)
    joined = "\n".join(out)
    assert "src" in joined and "tests" in joined
    assert "┌" not in joined and "└" not in joined


def test_ansi_strip():
    lines = ["\x1b[31mERROR\x1b[0m"]
    out = _soft(lines)
    assert out[0] == "ERROR"


def test_download_speed():
    lines = ["1234.5/5678.9 kB 00:12 [00:45, 12.3MB/s]"]
    assert is_progress_line(lines[0])
    out, _ = collapse_progress_blocks(lines)
    assert out == ["[PROGRESS]"]
