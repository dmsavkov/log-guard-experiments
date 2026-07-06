"""Full lexical masking + structural standardization for DRAIN clustering (v0.17)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from loguru import logger

from log_guard.preprocess.char_clean import clean_line_chars

# Domain-specific masks (applied in order; case preserved unless case_fold=True).
_TIMESTAMP = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?|"
    r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}|"
    r"\d{2}:\d{2}:\d{2}(?:\.\d{3})?)\b"
)
_IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\b")
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_PORT = re.compile(r"(?<![\w.])(?:port[=\s:]+)(\d{2,5})\b", re.IGNORECASE)
_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_MAC = re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b")
_PID = re.compile(r"\b(?:pid[=\s:]+)?(\d{4,})\b", re.IGNORECASE)
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_NUM = re.compile(r"(?<![\w.])(?:-?\d+\.\d+|-?\d+)(?![\w.:])")
_URL = re.compile(r"https?://\S+")
_PATH_UNIX = re.compile(r"(?<![\w])/(?:[\w.\-]+/)+[\w.\-]+")
_PATH_WIN = re.compile(r"[A-Za-z]:\\(?:[\w.\-\\]+\\)*[\w.\-]+")
_RANK = re.compile(r"\[(?:Rank|GPU|rank|gpu)[-\s]?\d+\]", re.IGNORECASE)
_VENV = re.compile(
    r"(?:/[\w.-]+/)(?:site-packages|dist-packages|lib/python[\d.]+/site-packages)"
    r"|AppData/Local/[\w/]+|/kaggle/working/[\w.-]+",
    re.IGNORECASE,
)
_TENSOR_BLOCK = re.compile(
    r"(?:tensor|array|ndarray)\([^)]{80,}\)",
    re.DOTALL | re.IGNORECASE,
)
_BRACKET_FLOAT_ARRAY = re.compile(
    r"\[(?:\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*,\s*){4,}"
    r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*\]"
)


@dataclass
class LexicalMaskStats:
    input_lines: int = 0
    output_lines: int = 0
    chars_before: int = 0
    chars_after: int = 0
    progress_dropped: int = 0


_PUNCT_STRIP = re.compile(r"[,\"'`\-]+")
_GHOST_CLUSTER_PUNCT = re.compile(r"[@$^&?*!;'`~<>\\|№#.,/\\:;=\-+_\[\]\(\)\{\}\"]+")
_GHOST_PROTECTED = re.compile(r"(\[#\d+\]|\[T\d+\]|\[PROGRESS\]|### Block \d+)")
_LEXICAL_PROTECTED = re.compile(r"(\[#\d+\]|\[T\d+\]|\[PROGRESS\]|### Block \d+)")


def _protect_lexical_tokens(line: str) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def _prot(m: re.Match[str]) -> str:
        tokens.append(m.group(1))
        return f"\x00LG{len(tokens) - 1}\x00"

    return _LEXICAL_PROTECTED.sub(_prot, line), tokens


def _restore_lexical_tokens(line: str, tokens: list[str]) -> str:
    for i, tok in enumerate(tokens):
        line = line.replace(f"\x00LG{i}\x00", tok)
    return line


def _strip_ghost_cluster_punct(line: str) -> str:
    tokens: list[str] = []

    def _prot(m: re.Match[str]) -> str:
        tokens.append(m.group(1))
        return f"__G{len(tokens) - 1}__"

    masked = _GHOST_PROTECTED.sub(_prot, line)
    stripped = _GHOST_CLUSTER_PUNCT.sub(" ", masked)
    stripped = re.sub(r"[ \t]+", " ", stripped).strip()
    for i, tok in enumerate(tokens):
        stripped = stripped.replace(f"__G{i}__", tok)
    return stripped


def mask_line_lexical(
    line: str,
    *,
    case_fold: bool = False,
    strip_progress: bool = True,
    remove_all_numbers: bool = False,
    mask_ip: bool = True,
    strip_punct: bool = True,
    ghost_cluster_strip: bool = False,
) -> str | None:
    """Apply full lexical mask to one line. Returns None if line should be dropped."""
    cleaned, delta = clean_line_chars(
        line,
        ansi_control=True,
        progress_mode="drop" if strip_progress else "collapse",
        mask_arrays=False,
        ws_tabs=False,
        special_strip=False,
    )
    if cleaned is None:
        return None
    s = cleaned
    s, protected = _protect_lexical_tokens(s)
    s = _URL.sub("<URL>", s)
    s = _PATH_WIN.sub("<PATH>", s)
    s = _PATH_UNIX.sub("<PATH>", s)
    s = _VENV.sub("<WORKSPACE>", s)
    s = _TIMESTAMP.sub("<TIMESTAMP>", s)
    if mask_ip:
        s = _IPV6.sub("<IP>", s)
        s = _IPV4.sub("<IP>", s)
        s = _PORT.sub(r"port=<PORT>", s)
    s = _UUID.sub("<UUID>", s)
    s = _MAC.sub("<MAC>", s)
    s = _HEX.sub("<HEX>", s)
    s = _RANK.sub("<RANK>", s)
    s = _TENSOR_BLOCK.sub("[Tensor: masked]", s)
    s = _BRACKET_FLOAT_ARRAY.sub("[FLOAT_ARRAY_MASKED]", s)
    # PID after hex to avoid eating hex digits; bracket PIDs from temporal strip kept.
    s = _PID.sub("<PID>", s)
    s = _NUM.sub("<NUM>", s)
    if remove_all_numbers:
        s = re.sub(r"[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", " ", s)
        s = re.sub(r"<NUM>", " ", s)
    if strip_punct:
        s = _PUNCT_STRIP.sub(" ", s)
    if ghost_cluster_strip:
        s = _strip_ghost_cluster_punct(s)
    s = _restore_lexical_tokens(s, protected)
    s = re.sub(r"[ \t]+", " ", s).strip()
    if case_fold:
        s = s.lower()
    return s or None


def lexical_mask_lines(
    lines: list[str],
    *,
    case_fold: bool = False,
    strip_progress: bool = True,
    remove_all_numbers: bool = False,
    mask_ip: bool = True,
    strip_punct: bool = True,
) -> tuple[list[str], LexicalMaskStats]:
    stats = LexicalMaskStats(
        input_lines=len(lines),
        chars_before=sum(len(ln) for ln in lines),
    )
    out: list[str] = []
    for ln in lines:
        masked = mask_line_lexical(
            ln,
            case_fold=case_fold,
            strip_progress=strip_progress,
            remove_all_numbers=remove_all_numbers,
            mask_ip=mask_ip,
            strip_punct=strip_punct,
        )
        if masked is None:
            stats.progress_dropped += 1
            continue
        out.append(masked)
    stats.output_lines = len(out)
    stats.chars_after = sum(len(ln) for ln in out)
    logger.info(
        "lexical_mask: {} → {} lines, progress dropped {}",
        stats.input_lines,
        stats.output_lines,
        stats.progress_dropped,
    )
    return out, stats


def stats_dict(stats: LexicalMaskStats) -> dict:
    return asdict(stats)
