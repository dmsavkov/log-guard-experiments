"""Stack-trace-specific lexical masks (<LNUM>, <MEM>, <DIR>) for v0.19."""

from __future__ import annotations

import re

# Line numbers in frame headers: File "x", line 402
_LINE_IN_FRAME = re.compile(r'(,\s*)line\s+\d+', re.IGNORECASE)
# Memory addresses after "at"
_MEM_ADDR = re.compile(r"\bat\s+0x[0-9a-fA-F]+\b")
# Long path segments — collapse directory tails to <DIR>
_PATH_UNIX = re.compile(r"(?<![\w])/(?:[\w.\-]+/)+[\w.\-]+")
_PATH_WIN = re.compile(r"[A-Za-z]:\\(?:[\w.\-\\]+\\)*[\w.\-]+")
# pytest-runner / tmp hashed dirs
_TMP_DIR = re.compile(r"/tmp/[\w.\-]+/", re.IGNORECASE)


def mask_stacktrace_line(line: str) -> str:
    """Apply stack-trace lexical masks on one line."""
    s = line
    s = _MEM_ADDR.sub(" at <MEM>", s)
    s = _LINE_IN_FRAME.sub(r"\1line <LNUM>", s)
    s = _TMP_DIR.sub("/<DIR>/", s)
    s = _PATH_WIN.sub("<DIR>", s)
    s = _PATH_UNIX.sub("<DIR>", s)
    return s


def mask_stacktrace_lines(lines: list[str]) -> list[str]:
    return [mask_stacktrace_line(ln) for ln in lines]
