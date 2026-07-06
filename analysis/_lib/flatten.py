"""Canonical JSON flattening and semantic config comparison."""

from __future__ import annotations

from typing import Any

_SCALAR_TYPES = (str, int, float, bool, type(None))


def _is_scalar(value: Any) -> bool:
    return isinstance(value, _SCALAR_TYPES)


def flatten_json(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested JSON to scalar leaves with stable dot paths."""
    out: dict[str, Any] = {}
    if _is_scalar(obj):
        key = prefix or "value"
        out[key] = obj
        return out
    if isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            path = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_json(obj[k], path))
        return out
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}.{i}" if prefix else str(i)
            out.update(flatten_json(item, path))
        return out
    key = prefix or "value"
    out[key] = str(obj)
    return out


def values_semantically_equal(a: Any, b: Any) -> bool:
    """Deep equality; dict key order ignored, list index order matters."""
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return float(a) == float(b)
        return False
    if _is_scalar(a):
        return a == b
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(values_semantically_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(values_semantically_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def config_variance_keys(configs: list[dict[str, Any]]) -> list[str]:
    """Paths where configs semantically differ across any pair."""
    if len(configs) < 2:
        return []
    flats = [flatten_json(c) for c in configs]
    all_keys = sorted({k for f in flats for k in f})
    differing: list[str] = []
    for key in all_keys:
        values = [f.get(key) for f in flats]
        ref = values[0]
        if any(not values_semantically_equal(ref, v) for v in values[1:]):
            differing.append(key)
    return differing
