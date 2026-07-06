"""Pre-Drain masking: tensors, high-entropy blobs, JSON blocks."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from log_guard.preprocess.vocab import entropy_stripped, json_ref, tensor_meta

_TENSOR = re.compile(
    r"tensor\([^)]*(?:\)[^)]*)*\)",
    re.IGNORECASE | re.DOTALL,
)
_TENSOR_SHAPE = re.compile(r"shape=\(?([^\)]+)\)?", re.IGNORECASE)
_TENSOR_DTYPE = re.compile(r"dtype=([\w.]+)", re.IGNORECASE)
_JSON_BLOCK = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


@dataclass(frozen=True)
class MaskStats:
    tensors_replaced: int
    entropy_stripped: int
    json_replaced: int


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _replace_tensor(match: re.Match[str]) -> str:
    blob = match.group(0)
    shape_m = _TENSOR_SHAPE.search(blob)
    dtype_m = _TENSOR_DTYPE.search(blob)
    shape = shape_m.group(1) if shape_m else "unknown"
    dtype = dtype_m.group(1) if dtype_m else ""
    return tensor_meta(shape=shape, dtype=dtype)


def _replace_json(match: re.Match[str]) -> str:
    blob = match.group(0)
    try:
        parsed = json.loads(blob)
        keys = ",".join(list(parsed.keys())[:8]) if isinstance(parsed, dict) else ""
    except json.JSONDecodeError:
        keys = ""
    ref_id = hashlib.sha256(blob.encode()).hexdigest()[:8]
    size_kb = len(blob) / 1024
    return json_ref(ref_id, size_kb, keys)


def mask_line(line: str, *, entropy_threshold: float = 6.5) -> tuple[str, dict[str, int]]:
    counts = {"tensors_replaced": 0, "entropy_stripped": 0, "json_replaced": 0}
    out = line

    def tensor_sub(m: re.Match[str]) -> str:
        counts["tensors_replaced"] += 1
        return _replace_tensor(m)

    out, n = _TENSOR.subn(tensor_sub, out)
    if n:
        counts["tensors_replaced"] = n

    if shannon_entropy(out) > entropy_threshold and len(out) > 80:
        counts["entropy_stripped"] = 1
        return entropy_stripped(len(out) / 1024), counts

    def json_sub(m: re.Match[str]) -> str:
        if len(m.group(0)) < 120:
            return m.group(0)
        counts["json_replaced"] += 1
        return _replace_json(m)

    out = _JSON_BLOCK.sub(json_sub, out)
    return out, counts


def mask_lines(lines: list[str], *, entropy_threshold: float = 6.5) -> tuple[list[str], MaskStats]:
    out: list[str] = []
    totals = {"tensors_replaced": 0, "entropy_stripped": 0, "json_replaced": 0}
    for line in lines:
        masked, counts = mask_line(line, entropy_threshold=entropy_threshold)
        out.append(masked)
        for k, v in counts.items():
            totals[k] += v
    return out, MaskStats(**totals)
