"""Flatten traceback blocks into TRACE graph strings."""

from __future__ import annotations

import re
from dataclasses import dataclass

from log_guard.preprocess.vocab import trace_graph

_TB_START = re.compile(r"traceback \(most recent call last\):", re.IGNORECASE)
_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\w+)')
_ERROR_LINE = re.compile(r"^(\w+(?:Error|Exception)): (.+)$")


@dataclass(frozen=True)
class TracebackStats:
    blocks_compacted: int


def _compact_block(block_lines: list[str]) -> str:
    frames: list[str] = []
    error = ""
    for line in block_lines:
        fm = _FRAME.search(line)
        if fm:
            func = fm.group(3)
            frames.append(f"{func}()")
        em = _ERROR_LINE.match(line.strip())
        if em:
            error = f"{em.group(1)}: {em.group(2)[:120]}"
    path = " -> ".join(frames)
    if error:
        path = f"{path} -> {error}" if path else error
    return trace_graph(path) if path else "\n".join(block_lines[:3])


def compact_tracebacks(lines: list[str]) -> tuple[list[str], TracebackStats]:
    out: list[str] = []
    block: list[str] = []
    in_tb = False
    compacted = 0

    def flush_block() -> None:
        nonlocal compacted
        if block:
            out.append(_compact_block(block))
            compacted += 1
            block.clear()

    for line in lines:
        if _TB_START.search(line):
            if in_tb:
                flush_block()
            in_tb = True
            block = [line]
            continue
        if in_tb:
            if line.strip() and not line.startswith(" ") and "file" not in line.lower():
                block.append(line)
                flush_block()
                in_tb = False
                continue
            block.append(line)
            continue
        out.append(line)

    if in_tb and block:
        flush_block()

    return out, TracebackStats(blocks_compacted=compacted)
