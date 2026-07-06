"""Extract compact warning/error/metric lines."""

from __future__ import annotations

import re
from dataclasses import dataclass

from log_guard.log_filter import is_priority_line
from log_guard.preprocess.path_prune import prune_line
from log_guard.preprocess.pattern_rules import line_matches_patterns
from log_guard.preprocess.signature_only import to_signature
from log_guard.preprocess.vocab import err_compact, metric_line, warn_compact

_WARN = re.compile(r"\b(WARNING|WARN|UserWarning|FutureWarning)\b", re.IGNORECASE)
# Real faults only — avoid matching "traceback tail" inside phase descriptions.
_TRACEBACK_START = re.compile(r"Traceback\s*\(most recent call last\)", re.IGNORECASE)
_ERR = re.compile(
    r"(Traceback\s*\(most recent|"
    r"\b(CUDAOutOfMemory|SyntaxError|RuntimeError|ValueError|TypeError|KeyError|"
    r"ImportError|ModuleNotFoundError|AttributeError|IndentationError)\b|"
    r"^\s*(ERROR|CRITICAL)\s*[:|]|"
    r"\bException:\s|failed with)",
    re.IGNORECASE | re.MULTILINE,
)
_AUTH_FAIL = re.compile(r"(authentication failure|failed password|invalid user|brute[- ]?force)", re.IGNORECASE)
_SECURITY = re.compile(
    r"(buffer overflow|format string|nop sled|exploit|shellcode|segfault|"
    r"denied|forbidden|unauthorized|intrusion|sql injection)",
    re.IGNORECASE,
)
_ZERO_BYTE = re.compile(r"\b0\s*(?:byte|bytes)\b", re.IGNORECASE)
_PHASE_TRACK = re.compile(
    r"Phase\s+\d+\s+Track|inference_strategy|===\s*scripts/run\.py",
    re.IGNORECASE,
)
_PASS_RATE = re.compile(
    r"pass_rate=([\d.]+).*?(?:pre_syntax=(\d+))?.*?(?:post_syntax=(\d+))?",
    re.IGNORECASE,
)
_EXPERIMENT = re.compile(r"(repair_|parallel3|code_eval|eval_only|MBPP|Phase \d+)", re.IGNORECASE)
_PATH_IN_MSG = re.compile(r"(?:[A-Za-z]:)?[/\\][\w./\\-]{20,}")


@dataclass(frozen=True)
class WarnErrStats:
    input_lines: int
    output_lines: int
    metrics_found: int
    duplicates_dropped: int
    context_lines_added: int


def _strip_paths(msg: str) -> str:
    return _PATH_IN_MSG.sub("[PATH]", msg)


def _is_phase_description(line: str) -> bool:
    """Phase/track config lines are not runtime faults."""
    return bool(_PHASE_TRACK.search(line)) and not _TRACEBACK_START.search(line)


def _is_crash_line(line: str) -> bool:
    if _is_phase_description(line):
        return False
    return bool(_TRACEBACK_START.search(line) or _ERR.search(line))


def _dedup_key(line: str, compact: str, *, normalize_signatures: bool) -> str:
    if compact.startswith(("METRIC", "WARN", "ERR")):
        return compact
    if normalize_signatures:
        return to_signature(line)
    return compact


def _compact_line(
    line: str,
    *,
    normalize_signatures: bool,
    extra_patterns: list[str] | None = None,
) -> str | None:
    pruned, _ = prune_line(line)
    base = to_signature(pruned) if normalize_signatures else pruned.strip()
    msg = _strip_paths(base)
    if len(msg) > 300:
        msg = msg[:297] + "..."

    pr = _PASS_RATE.search(line)
    if pr:
        extra: dict[str, str] = {}
        if pr.group(2) is not None:
            extra["pre_syntax"] = pr.group(2)
        if pr.group(3) is not None:
            extra["post_syntax"] = pr.group(3)
        return metric_line("pass_rate", pr.group(1), **extra)

    if _is_phase_description(line):
        return msg
    if extra_patterns and line_matches_patterns(line, extra_patterns):
        return err_compact(msg)
    if _TRACEBACK_START.search(line) or (_ERR.search(line) and not _is_phase_description(line)):
        return err_compact(msg)
    if _AUTH_FAIL.search(line) or _SECURITY.search(line) or _ZERO_BYTE.search(line):
        return err_compact(msg)
    if _WARN.search(line):
        return warn_compact(msg)
    if is_priority_line(line):
        return msg
    if _EXPERIMENT.search(line):
        return msg
    return None


def extract_warn_err(
    lines: list[str],
    *,
    normalize_signatures: bool = False,
    traceback_context: int = 0,
    context_window: int = 0,
    extra_patterns: list[str] | None = None,
) -> tuple[list[str], WarnErrStats]:
    """Extract warn/err/metric lines with optional signature dedup and traceback context."""
    crash_context: set[int] = set()
    if traceback_context > 0:
        radius = int(traceback_context)
        for i, line in enumerate(lines):
            if _is_crash_line(line):
                for j in range(max(0, i - radius), min(len(lines), i + radius + 1)):
                    crash_context.add(j)

    out: list[str] = []
    seen: set[str] = set()
    metrics = 0
    duplicates = 0
    context_added = 0
    general_context: set[int] = set()
    radius2 = int(context_window) if context_window and context_window > 0 else 0

    for i, line in enumerate(lines):
        compact = _compact_line(
            line,
            normalize_signatures=normalize_signatures,
            extra_patterns=extra_patterns,
        )
        if compact:
            key = _dedup_key(line, compact, normalize_signatures=normalize_signatures)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            out.append(compact)
            if radius2:
                for j in range(max(0, i - radius2), min(len(lines), i + radius2 + 1)):
                    general_context.add(j)
            if compact.startswith("METRIC"):
                metrics += 1
            continue

        if i in crash_context or i in general_context:
            ctx = to_signature(line) if normalize_signatures else line.strip()
            ctx = _strip_paths(ctx)
            if not ctx:
                continue
            key = f"ctx:{ctx}"
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            out.append(f"CTX {ctx}")
            context_added += 1

    return out, WarnErrStats(
        input_lines=len(lines),
        output_lines=len(out),
        metrics_found=metrics,
        duplicates_dropped=duplicates,
        context_lines_added=context_added,
    )
