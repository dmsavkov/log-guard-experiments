"""Block chunking tests."""

from log_guard.preprocess.block_chunk import chunk_line_boundaries


def test_line_boundaries_default():
    bounds = chunk_line_boundaries(650, mode="lines", block_size=300)
    assert bounds == [(1, 300), (301, 600), (601, 650)]


def test_char_boundaries_respects_budget():
    lines = ["x" * 5000 for _ in range(10)]
    bounds = chunk_line_boundaries(len(lines), mode="chars", block_char_budget=12000, lines=lines)
    assert bounds[0][0] == 1
    assert sum(hi - lo + 1 for lo, hi in bounds) == len(lines)
