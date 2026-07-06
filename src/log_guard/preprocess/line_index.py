"""Build line-indexed payloads for reference-based distillation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from log_guard.preprocess.warn_err import extract_warn_err

_REF_PREFIX = re.compile(r"^(METRIC|WARN|ERR|CTX)\b")


@dataclass(frozen=True)
class LineIndexStats:
    indexed_lines: int
    hint_lines: int


def _hint_words(line: str, *, n: int = 4) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]{3,}", line)
    if not tokens:
        return line[:40]
    return " ".join(tokens[:n])


def build_indexed_payload(
    lines: list[str],
    *,
    normalize_signatures: bool = True,
) -> tuple[str, LineIndexStats]:
    """Number every line; emit keyword hints for warn/err/metric lines."""
    indexed = [f"L{i:03d}|{ln}" for i, ln in enumerate(lines, start=1)]
    compact, _ = extract_warn_err(lines, normalize_signatures=normalize_signatures)
    hints: list[str] = []
    for cl in compact:
        # Find best matching source line by shared tokens.
        key = _hint_words(cl, n=3)
        best_idx = 1
        best_score = -1
        for i, ln in enumerate(lines, start=1):
            score = sum(1 for t in key.split() if t.lower() in ln.lower())
            if score > best_score:
                best_score = score
                best_idx = i
        hints.append(f"H{best_idx:03d}|{key}")

    payload = "## INDEX\n" + "\n".join(indexed) + "\n\n## HINTS\n" + "\n".join(hints)
    return payload, LineIndexStats(indexed_lines=len(indexed), hint_lines=len(hints))
