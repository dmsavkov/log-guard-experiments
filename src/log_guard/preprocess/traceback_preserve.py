"""Preserve full traceback blocks verbatim for LLM diagnosis."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TB_START = re.compile(r"Traceback\s*\(most recent call last\)", re.IGNORECASE)
_FRAME = re.compile(r'^\s*File "')


@dataclass(frozen=True)
class TracebackPreserveStats:
    blocks_preserved: int
    context_lines_added: int


def preserve_traceback_blocks(
    lines: list[str],
    *,
    context_before: int = 0,
    context_after: int = 3,
) -> tuple[list[str], TracebackPreserveStats]:
    """Replace traceback spans with [TRACEBACK] blocks; optional context lines."""
    out: list[str] = []
    block: list[str] = []
    in_tb = False
    blocks = 0
    ctx_added = 0
    i = 0
    n = len(lines)

    def flush(start_idx: int, end_idx: int) -> None:
        nonlocal blocks, ctx_added
        if not block:
            return
        before = max(0, start_idx - context_before)
        for j in range(before, start_idx):
            if lines[j].strip():
                out.append(f"CTX {lines[j].strip()}")
                ctx_added += 1
        out.append("[TRACEBACK]")
        out.extend(block)
        out.append("[/TRACEBACK]")
        after_end = min(n, end_idx + 1 + context_after)
        for j in range(end_idx + 1, after_end):
            if lines[j].strip():
                out.append(f"CTX {lines[j].strip()}")
                ctx_added += 1
        blocks += 1
        block.clear()

    while i < n:
        line = lines[i]
        if _TB_START.search(line):
            if in_tb:
                flush(tb_start, i - 1)
            in_tb = True
            tb_start = i
            block = [line]
            i += 1
            continue
        if in_tb:
            if line.strip() and not line.startswith(" ") and not _FRAME.match(line):
                block.append(line)
                flush(tb_start, i)
                in_tb = False
                i += 1
                continue
            block.append(line)
            i += 1
            continue
        out.append(line)
        i += 1

    if in_tb and block:
        flush(tb_start, n - 1)

    return out, TracebackPreserveStats(blocks_preserved=blocks, context_lines_added=ctx_added)
