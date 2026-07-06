"""Load external error/warning pattern terms for anomaly extraction."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
# helpers/patterns.txt is canonical; temp/patterns.txt kept for legacy overrides.
_DEFAULT_PATTERNS_FILE = _PROJECT_ROOT / "helpers" / "patterns.txt"
_FALLBACK_PATTERNS_FILE = _PROJECT_ROOT / "temp" / "patterns.txt"


def load_pattern_terms(path: Path | str | None = None) -> list[str]:
    """Parse quoted comma-separated pattern terms from patterns.txt."""
    p = Path(path) if path else _DEFAULT_PATTERNS_FILE
    if not p.is_file() and not path and _FALLBACK_PATTERNS_FILE.is_file():
        p = _FALLBACK_PATTERNS_FILE
    if not p.is_file():
        return []
    text = p.read_text(encoding="utf-8", errors="ignore")
    terms = re.findall(r'"([^"]+)"', text)
    # Longest first so specific phrases match before substrings.
    return sorted({t.strip() for t in terms if t.strip()}, key=len, reverse=True)


@lru_cache(maxsize=4)
def cached_pattern_terms(path_str: str) -> tuple[str, ...]:
    return tuple(load_pattern_terms(path_str))


def line_matches_patterns(line: str, patterns: list[str] | tuple[str, ...]) -> bool:
    low = line.lower()
    return any(term.lower() in low for term in patterns)
