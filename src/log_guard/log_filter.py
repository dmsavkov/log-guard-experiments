"""Deterministic log compression before LLM distillation."""

import re
from dataclasses import dataclass

from loguru import logger

# Lines we always keep regardless of noise filters.
_PRIORITY = re.compile(
    r"(pass_rate|code05e|traceback|exception|error:|failed|syntax error|"
    r"experiment|eval_only|predictions|repair_|parallel3|MBPP|CodeRM)",
    re.IGNORECASE,
)
_PROGRESS = re.compile(r"(sandbox:\s*\d+%|\|\s*\d+/\d+\s*\[|\d+/\d+\s*\[.*it/s\]|"
                       r"Generating \w+ split:|Map:\s*\d+%|\d+/\d+\s*\[)")
_DUPLICATE_WARN = re.compile(
    r"(Unable to register cuFFT|computation placer already registered|"
    r"TRANSFORMERS_CACHE is deprecated|trust_remote_code)",
    re.IGNORECASE,
)
_BLANK_OR_TRIVIAL = re.compile(r"^\s*[\],}\)]?\s*$")


@dataclass(frozen=True)
class FilterStats:
    input_lines: int
    output_lines: int
    dropped_progress: int
    dropped_duplicate_warn: int
    dropped_consecutive_dup: int
    dropped_trivial: int
    priority_kept: int


def is_priority_line(line: str) -> bool:
    """Lines that must survive compression (metrics, errors, experiments)."""
    return bool(_PRIORITY.search(line))


def _is_priority(line: str) -> bool:
    return is_priority_line(line)


def filter_log_lines(lines: list[str]) -> tuple[list[str], FilterStats]:
    """Drop tqdm/progress noise, repeated warnings, and consecutive duplicates."""
    out: list[str] = []
    dropped_progress = 0
    dropped_duplicate_warn = 0
    dropped_consecutive_dup = 0
    dropped_trivial = 0
    priority_kept = 0
    seen_warns: set[str] = set()
    last_line: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _is_priority(line):
            out.append(line)
            priority_kept += 1
            last_line = stripped
            continue
        if _PROGRESS.search(line):
            dropped_progress += 1
            continue
        if _DUPLICATE_WARN.search(line):
            key = stripped[:120]
            if key in seen_warns:
                dropped_duplicate_warn += 1
                continue
            seen_warns.add(key)
        if _BLANK_OR_TRIVIAL.match(stripped):
            dropped_trivial += 1
            continue
        if last_line == stripped:
            dropped_consecutive_dup += 1
            continue
        out.append(line)
        last_line = stripped

    stats = FilterStats(
        input_lines=len(lines),
        output_lines=len(out),
        dropped_progress=dropped_progress,
        dropped_duplicate_warn=dropped_duplicate_warn,
        dropped_consecutive_dup=dropped_consecutive_dup,
        dropped_trivial=dropped_trivial,
        priority_kept=priority_kept,
    )
    logger.info(
        "Log filter: {} → {} lines (progress -{}, dup warn -{}, consec -{})",
        stats.input_lines,
        stats.output_lines,
        stats.dropped_progress,
        stats.dropped_duplicate_warn,
        stats.dropped_consecutive_dup,
    )
    return out, stats
