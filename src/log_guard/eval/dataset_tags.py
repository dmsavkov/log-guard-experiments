"""Resolve human-readable dataset tags for metrics.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from log_guard.eval.suites import MULTI_EVAL_SUITES

_DEFAULT_EVAL_ID = "10"


def infer_suite_for_eval_id(eval_id: str) -> str | None:
    for name, suite in MULTI_EVAL_SUITES.items():
        if eval_id in suite["eval_ids"]:
            return name
    return None


def infer_suite_from_results_path(metrics_path: Path) -> str | None:
    parts = metrics_path.parts
    if "multi_eval" not in parts:
        return None
    idx = parts.index("multi_eval")
    if idx + 1 < len(parts):
        return parts[idx + 1]
    return None


def resolve_dataset_tags(config: dict[str, Any]) -> dict[str, Any]:
    """Build top-level dataset fields for metrics.json."""
    suite = config.get("multi_eval_suite") or config.get("dataset_suite")
    eval_id = config.get("eval_id")
    eval_suite = config.get("eval_suite")

    if not suite and eval_id:
        suite = infer_suite_for_eval_id(str(eval_id))

    tags: dict[str, Any] = {}
    if suite:
        tags["multi_eval_suite"] = suite
    if eval_id is not None:
        tags["eval_id"] = str(eval_id)
    if eval_suite:
        tags["eval_suite"] = list(eval_suite)

    if suite and eval_id:
        tags["dataset"] = f"{suite}/{eval_id}"
    elif suite and eval_suite and not eval_id:
        tags["dataset"] = str(suite)
    elif eval_id:
        tags["dataset"] = str(eval_id)
    else:
        raw = config.get("input_raw", "")
        if raw:
            tags["dataset"] = Path(str(raw)).stem
        else:
            tags["dataset"] = _DEFAULT_EVAL_ID

    return tags


def apply_dataset_tags(metrics: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    metrics.update(resolve_dataset_tags(config))
    return metrics
