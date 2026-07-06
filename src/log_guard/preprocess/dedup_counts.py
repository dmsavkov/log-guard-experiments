"""Global fuzzy dedup that aggregates repeats with (×N) instead of deleting."""

from __future__ import annotations

import re
from dataclasses import dataclass

from log_guard.preprocess.dedup import _is_protected, _tokens, jaccard

_REPEAT_SUFFIX = re.compile(r" \(×\d+\)$")


@dataclass(frozen=True)
class DedupCountStats:
    input_lines: int
    output_lines: int
    collapsed: int


def global_dedup_count_lines(
    lines: list[str],
    *,
    threshold: float = 0.85,
) -> tuple[list[str], DedupCountStats]:
    """Keep first occurrence; append (×N) when similar lines repeat globally."""
    out: list[str] = []
    # token_set -> index in out, count
    registry: list[tuple[set[str], int, int]] = []
    collapsed = 0

    for line in lines:
        if _is_protected(line):
            out.append(line)
            registry.append((_tokens(line), len(out) - 1, 1))
            continue

        tok = _tokens(line)
        match_idx: int | None = None
        for i, (prev_tok, _, _) in enumerate(registry):
            if jaccard(tok, prev_tok) >= threshold:
                match_idx = i
                break

        if match_idx is not None:
            prev_tok, out_idx, cnt = registry[match_idx]
            registry[match_idx] = (prev_tok, out_idx, cnt + 1)
            collapsed += 1
            base = _REPEAT_SUFFIX.sub("", out[out_idx])
            out[out_idx] = f"{base} (×{cnt + 1})"
        else:
            out.append(line)
            registry.append((tok, len(out) - 1, 1))

    return out, DedupCountStats(
        input_lines=len(lines),
        output_lines=len(out),
        collapsed=collapsed,
    )


def consecutive_collapse_lines(lines: list[str]) -> tuple[list[str], int]:
    """Merge exact consecutive duplicates into one line with (×N)."""
    if not lines:
        return [], 0
    out: list[str] = [lines[0]]
    count = 1
    merged = 0
    for line in lines[1:]:
        base_prev = _REPEAT_SUFFIX.sub("", out[-1])
        if line == base_prev:
            count += 1
            out[-1] = f"{base_prev} (×{count})"
            merged += 1
        else:
            out.append(line)
            count = 1
    return out, merged
