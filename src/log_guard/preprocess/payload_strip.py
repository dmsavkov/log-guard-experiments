"""Aggressive whitespace/punctuation stripping for token experiments."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PROTECTED = re.compile(r"pass_rate\s*=|pre_syntax\s*=|post_syntax\s*=", re.IGNORECASE)


@dataclass(frozen=True)
class StripStats:
    input_chars: int
    output_chars: int


def strip_punctuation_payload(text: str) -> tuple[str, StripStats]:
    """Remove punctuation/extra spaces; preserve metric token structure."""
    lines_out: list[str] = []
    for line in text.splitlines():
        if _PROTECTED.search(line):
            cleaned = re.sub(r"[^\w\s=.\-]", " ", line)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
        else:
            cleaned = re.sub(r"[^\w\s]", "", line.lower())
            cleaned = re.sub(r"\s+", "", cleaned)
        if cleaned:
            lines_out.append(cleaned)
    out = "\n".join(lines_out)
    return out, StripStats(input_chars=len(text), output_chars=len(out))
