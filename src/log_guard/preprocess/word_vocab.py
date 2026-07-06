"""Encode frequent long tokens with 2-char codes to shrink repetitive log vocabulary."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]{6,}")


@dataclass(frozen=True)
class WordVocabStats:
    encoded_tokens: int
    replacements: int
    vocab_chars: int


def _codes(n: int) -> list[str]:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    out: list[str] = []
    for a in alphabet:
        for b in alphabet:
            out.append(a + b)
            if len(out) >= n:
                return out
    return out


def encode_word_vocab(text: str, *, top_n: int = 15, min_len: int = 7) -> tuple[str, WordVocabStats]:
    counts: dict[str, int] = {}
    for tok in _TOKEN.findall(text):
        if len(tok) >= min_len:
            counts[tok] = counts.get(tok, 0) + 1

    ranked = sorted(counts.items(), key=lambda x: (-x[1], -len(x[0])))
    selected = ranked[:top_n]
    if not selected:
        return text, WordVocabStats(0, 0, 0)

    mapping = {word: code for word, code in zip([w for w, _ in selected], _codes(len(selected)), strict=True)}
    header = "VOCAB " + " ".join(f"{code}={word}" for word, code in mapping.items())

    out = text
    replacements = 0
    for word, code in mapping.items():
        new_out, n = re.subn(re.escape(word), code, out)
        if n:
            replacements += n
            out = new_out

    return header + "\n" + out, WordVocabStats(
        encoded_tokens=len(mapping),
        replacements=replacements,
        vocab_chars=len(header),
    )
