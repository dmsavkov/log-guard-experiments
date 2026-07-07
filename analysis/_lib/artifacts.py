"""Discover and load experiment run artifacts under results/."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from analysis._lib.paths import RESULTS_ROOT as DEFAULT_RESULTS_ROOT


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_run_path(rel: str, *, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    """Normalize a run path relative to results/ (or absolute)."""
    p = Path(rel.replace("\\", "/"))
    if p.is_absolute():
        return p.resolve()
    parts = p.parts
    if parts and parts[0] == "results":
        p = Path(*parts[1:])
    return (results_root / p).resolve()


def _is_multi_eval_subrun_dir(run_dir: Path, results_root: Path) -> bool:
    """Per-eval artifacts under .../intermediate/eval_*/ are not top-level runs."""
    try:
        rel = run_dir.relative_to(results_root)
    except ValueError:
        return False
    parts = rel.parts
    for i, part in enumerate(parts):
        if part == "intermediate" and i + 1 < len(parts) and parts[i + 1].startswith("eval_"):
            return True
    return False


def discover_run_dirs(results_root: Path = DEFAULT_RESULTS_ROOT) -> list[Path]:
    if not results_root.is_dir():
        logger.warning("Results root does not exist: {}", results_root)
        return []
    run_dirs = sorted(
        d
        for d in {p.parent for p in results_root.rglob("metrics.json")}
        if not _is_multi_eval_subrun_dir(d, results_root)
    )
    logger.info("Found {} run directories under {}", len(run_dirs), results_root)
    return run_dirs


def infer_path_fields(run_dir: Path, results_root: Path) -> dict[str, str]:
    rel = run_dir.relative_to(results_root)
    parts = rel.parts
    ts_re = re.compile(r"^\d{8}T\d{6}Z$")
    eval_id = ""
    # terminal_bench/{suite}/{experiment}/{timestamp}
    if len(parts) >= 4 and parts[0] == "terminal_bench" and ts_re.match(parts[3]):
        return {
            "run_dir": str(rel).replace("\\", "/"),
            "topic": parts[0],
            "experiment": parts[2],
            "run_timestamp": parts[3],
            "eval_id": parts[1],
        }
    # multi_eval/{suite}/{experiment}/{timestamp}
    if len(parts) >= 2 and parts[0] == "multi_eval":
        topic = f"{parts[0]}/{parts[1]}"
        experiment = parts[2] if len(parts) >= 3 else run_dir.parent.name
        timestamp = parts[3] if len(parts) >= 4 else run_dir.name
    else:
        topic = parts[0] if parts else ""
        experiment = parts[1] if len(parts) >= 2 else run_dir.parent.name
        if len(parts) >= 4 and not ts_re.match(parts[2]):
            eval_id = parts[2]
            timestamp = parts[3]
        else:
            timestamp = parts[2] if len(parts) >= 3 else run_dir.name
    out = {
        "run_dir": str(rel).replace("\\", "/"),
        "topic": topic,
        "experiment": experiment,
        "run_timestamp": timestamp,
    }
    if eval_id:
        out["eval_id"] = eval_id
    return out


def parse_run_timestamp(run_dir: Path, metrics: dict[str, Any] | None = None) -> str:
    raw = (metrics or {}).get("run_timestamp") or run_dir.name
    if not isinstance(raw, str):
        return run_dir.name
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d_%H%M%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).isoformat(sep=" ")
        except ValueError:
            continue
    return raw


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    topic: str
    experiment: str
    run_timestamp: str
    rel_path: str
    metrics: dict[str, Any]
    config: dict[str, Any]
    manifest: dict[str, Any] | None

    def path_for(self, name: str) -> Path:
        return self.run_dir / name


def load_run(run_dir: Path, results_root: Path = DEFAULT_RESULTS_ROOT) -> RunArtifacts | None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    metrics = _load_json(metrics_path)
    if not isinstance(metrics, dict):
        logger.warning("Invalid metrics.json at {}", run_dir)
        return None

    config: dict[str, Any] = {}
    config_path = run_dir / "config.json"
    if config_path.is_file():
        loaded = _load_json(config_path)
        if isinstance(loaded, dict):
            config = loaded

    manifest: dict[str, Any] | None = None
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        loaded = _load_json(manifest_path)
        if isinstance(loaded, dict):
            manifest = loaded

    fields = infer_path_fields(run_dir, results_root)
    if fields.get("eval_id") and "eval_id" not in config:
        config = {**config, "eval_id": fields["eval_id"]}
    return RunArtifacts(
        run_dir=run_dir,
        topic=fields["topic"],
        experiment=fields["experiment"],
        run_timestamp=parse_run_timestamp(run_dir, metrics),
        rel_path=fields["run_dir"],
        metrics=metrics,
        config=config,
        manifest=manifest,
    )
