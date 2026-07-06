"""Strip log lines down to compact "signatures".

Goal: reduce token waste from timestamps / loguru scaffolding while keeping the
semantic payload: level, origin, and message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SignatureStats:
    input_lines: int
    output_lines: int
    changed_lines: int


_LOGURU = re.compile(
    r"^\s*(?:\x1b\[[0-9;]*m)*"  # optional ANSI
    r"(?P<ts>\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s*\|\s*"
    r"(?P<level>[A-Z]+)\s*\|\s*"
    r"(?P<origin>[^|]+?)\s*:\s*"
    r"(?P<msg>.*)$"
)

# Fallback: keep "LEVEL: message" patterns.
_LEVEL_PREFIX = re.compile(r"^\s*(?P<level>[A-Z]{3,10})\s*[:\-]\s*(?P<msg>.+)$")


def to_signature(line: str) -> str:
    m = _LOGURU.match(line)
    if m:
        level = m.group("level").strip()
        origin = m.group("origin").strip()
        msg = m.group("msg").strip()
        return f"{level} {origin} — {msg}"
    m2 = _LEVEL_PREFIX.match(line)
    if m2:
        return f"{m2.group('level').strip()} — {m2.group('msg').strip()}"
    return line.strip()


def signature_only(lines: list[str]) -> tuple[list[str], SignatureStats]:
    out: list[str] = []
    changed = 0
    for ln in lines:
        sig = to_signature(ln)
        if sig != ln.strip():
            changed += 1
        if sig:
            out.append(sig)
    return out, SignatureStats(input_lines=len(lines), output_lines=len(out), changed_lines=changed)

