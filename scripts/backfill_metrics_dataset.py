"""Backfill `dataset` / `eval_id` tags into existing metrics.json files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from log_guard.eval.dataset_tags import (
    apply_dataset_tags,
    infer_suite_for_eval_id,
    infer_suite_from_results_path,
    resolve_dataset_tags,
)
from log_guard.session import RESULTS_ROOT

_DEFAULT_EVAL_ID = "10"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _config_for_metrics(metrics_path: Path) -> dict:
    config_path = metrics_path.parent / "config.json"
    config = _load_json(config_path) if config_path.is_file() else {}

    suite = config.get("multi_eval_suite") or infer_suite_from_results_path(metrics_path)
    if not suite and config.get("eval_id"):
        suite = infer_suite_for_eval_id(str(config["eval_id"]))

    merged = {**config}
    if suite:
        merged["multi_eval_suite"] = suite
    if not merged.get("eval_id") and not merged.get("eval_suite"):
        suite_from_path = infer_suite_from_results_path(metrics_path)
        if suite_from_path:
            merged["multi_eval_suite"] = suite_from_path
            merged["eval_suite"] = _load_json(metrics_path).get("eval_suite")
    return merged


def backfill_metrics(metrics_path: Path, *, dry_run: bool = False) -> bool:
    metrics = _load_json(metrics_path)
    config = _config_for_metrics(metrics_path)
    target = resolve_dataset_tags(
        {
            **config,
            **{k: metrics.get(k) for k in ("eval_id", "eval_suite", "multi_eval_suite")},
        }
    )

    existing = {k: metrics.get(k) for k in ("dataset", "eval_id", "multi_eval_suite", "eval_suite")}
    changed = "dataset" not in metrics or any(
        target.get(k) != existing.get(k) for k in ("dataset", "eval_id", "multi_eval_suite", "eval_suite")
    )
    if not changed:
        return False

    if not dry_run:
        apply_dataset_tags(metrics, config)
        suite = metrics.get("multi_eval_suite")
        evals = metrics.get("evals")
        if suite and isinstance(evals, dict):
            for eid, bundle in evals.items():
                if isinstance(bundle, dict) and "dataset" not in bundle:
                    bundle["dataset"] = f"{suite}/{eid}"
        metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    return True


def iter_metrics_files(root: Path) -> list[Path]:
    return sorted(root.rglob("metrics.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill dataset tags in metrics.json")
    parser.add_argument(
        "--root",
        type=Path,
        default=RESULTS_ROOT,
        help="Results root (default: results/)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report only, do not write")
    args = parser.parse_args()

    updated = 0
    for path in iter_metrics_files(args.root):
        if backfill_metrics(path, dry_run=args.dry_run):
            updated += 1
            action = "would update" if args.dry_run else "updated"
            tags = resolve_dataset_tags(_config_for_metrics(path))
            print(f"{action}: {path.relative_to(args.root)} -> dataset={tags.get('dataset')}")

    print(f"Done: {updated} file(s) {'would be ' if args.dry_run else ''}updated")


if __name__ == "__main__":
    main()
