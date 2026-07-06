"""Golden snapshot harness — deterministic pipeline stages without LLM."""

from __future__ import annotations

from pathlib import Path

from experiments.registry import EXPERIMENTS
from log_guard.experiments.compression_v022 import run_compression_v022

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
DATA_RAW = ROOT / "data" / "eval_1" / "raw"


def baseline_v2_cfg(eval_id: str, *, force_ghost: bool = False) -> dict:
    exp_id = "v21_full_pipe_baseline_v2"
    if exp_id not in EXPERIMENTS:
        exp_id = "chars_v22_baseline"
    cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
    if force_ghost:
        cfg["force_ghost_all"] = True
    return cfg


def run_pipeline_dry(
    eval_id: str,
    *,
    exp_id: str | None = None,
    force_ghost: bool = False,
) -> Path:
    """Run v2 pipe dry-run; return session run_dir."""
    eid = exp_id or ("v21_full_pipe_baseline_v2" if "v21_full_pipe_baseline_v2" in EXPERIMENTS else "chars_v22_baseline")
    cfg = {**EXPERIMENTS[eid], "eval_id": eval_id}
    if force_ghost:
        cfg["force_ghost_all"] = True
    session = run_compression_v022(eid, cfg, preliminary=False, dry_run=True)
    return session.run_dir


def read_artifact(run_dir: Path, name: str) -> str:
    path = run_dir / "intermediate" / name
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / name
