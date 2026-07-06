"""Drop extremely long lines (often base64/json blobs)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LineLenFilterStats:
    input_lines: int
    output_lines: int
    dropped_long: int


def filter_long_lines(
    lines: list[str],
    *,
    max_len: int = 500,
) -> tuple[list[str], LineLenFilterStats]:
    out = [ln for ln in lines if len(ln) <= max_len]
    dropped = len(lines) - len(out)
    return out, LineLenFilterStats(
        input_lines=len(lines),
        output_lines=len(out),
        dropped_long=dropped,
    )
