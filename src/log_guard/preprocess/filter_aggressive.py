"""Aggressive line filtering beyond log_filter."""

from __future__ import annotations

import re
from dataclasses import dataclass

from log_guard.log_filter import is_priority_line
from log_guard.log_prep import clean_line
from log_guard.preprocess.masking import shannon_entropy

_PROGRESS = re.compile(
    r"(\d+%|it/s|eta \d|sandbox:\s*\d+%|\|\s*[#\s]+\||\d+/\d+\s*\[)",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class AggressiveFilterStats:
    dropped_progress: int
    dropped_entropy: int
    dropped_trivial: int


def filter_aggressive_lines(
    lines: list[str],
    *,
    entropy_threshold: float = 6.5,
) -> tuple[list[str], AggressiveFilterStats]:
    out: list[str] = []
    dropped_progress = 0
    dropped_entropy = 0
    dropped_trivial = 0

    for line in lines:
        cleaned = clean_line(line)
        if is_priority_line(cleaned):
            out.append(cleaned)
            continue
        if _PROGRESS.search(cleaned):
            dropped_progress += 1
            continue
        if len(cleaned) > 60 and shannon_entropy(cleaned) > entropy_threshold:
            dropped_entropy += 1
            continue
        collapsed = _WHITESPACE.sub(" ", cleaned).strip()
        if len(collapsed) < 4:
            dropped_trivial += 1
            continue
        out.append(collapsed)

    return out, AggressiveFilterStats(
        dropped_progress=dropped_progress,
        dropped_entropy=dropped_entropy,
        dropped_trivial=dropped_trivial,
    )
