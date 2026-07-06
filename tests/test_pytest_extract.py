"""Tier 6 — simplified pytest failure block extractor."""

from log_guard.preprocess.pytest_block_extract import extract_pytest_blocks

_BLOCK = """\
============================= FAILURES ==============================
___________________________ test_foo ___________________________

    def test_foo():
>       assert 1 == 2
E       assert 1 == 2

--- Captured stdout ---
noise
============================= short test summary info ==============================
FAILED tests/test_foo.py::test_foo - assert 1 == 2
"""


def test_block_boundary():
    lines = ["before", *_BLOCK.splitlines(), "after"]
    out, extracted = extract_pytest_blocks(lines)
    assert not any("FAILURES" in ln for ln in out)
    assert not any("short test summary" in ln for ln in out)
    assert extracted


def test_test_name_extract():
    _, extracted = extract_pytest_blocks(_BLOCK.splitlines())
    assert extracted[0][1] == "test_foo"


def test_e_lines_multiline():
    _, extracted = extract_pytest_blocks(_BLOCK.splitlines())
    telegraphic = extracted[0][2]
    assert "E" in telegraphic and "assert" in telegraphic


def test_gt_line_capture():
    _, extracted = extract_pytest_blocks(_BLOCK.splitlines())
    assert ">" in extracted[0][2]


def test_captured_stdout_stop():
    _, extracted = extract_pytest_blocks(_BLOCK.splitlines())
    assert "Captured stdout" not in extracted[0][2]


def test_short_summary_delete():
    lines = _BLOCK.splitlines()
    out, _ = extract_pytest_blocks(lines)
    assert not any("short test summary" in ln.lower() for ln in out)


def test_setup_teardown_header():
    block = """\
============================= FAILURES ==============================
____ ERROR at setup of test_bar ____

> fixture crash
E   RuntimeError: boom
============================= short test summary info ==============================
"""
    _, extracted = extract_pytest_blocks(block.splitlines())
    assert "test_bar" in extracted[0][1]
