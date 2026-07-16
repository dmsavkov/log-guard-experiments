"""Dry-run stage parity vs SOTA experiment runs on eval 10 + linux."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from log_guard.experiments.compression_v023 import run_compression_v023
from log_guard.lg.preprocess_input import prepare_log_lines
from log_guard.lg.session import LgRunSession
from log_guard.lg.v23_config import build_v23_full_pipe_baseline_v3_cfg
from log_guard.pipeline.v23_runner import run_v23_stages
from log_guard.experiments.compression_v021 import _save_passthrough

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "eval_1" / "raw"

SOTA_CASES = [
    (
        "10",
        ROOT / "results" / "v0.23" / "v23_full_pipe_baseline_v3" / "10" / "20260707T120534Z",
    ),
    (
        "linux",
        ROOT / "results" / "v0.23" / "v23_full_pipe_baseline_v3" / "linux" / "20260706T201025Z",
    ),
]

ASSEMBLY_TOLERANCE = 0.12


def _run_lg_dry(raw: str, run_id: str = "test") -> LgRunSession:
    session = LgRunSession(run_id)
    exp_cfg = {
        **build_v23_full_pipe_baseline_v3_cfg(),
        "warning_extract": False,
        "skip_warning_extract": True,
    }
    lines, raw_for_time = prepare_log_lines(raw)
    stages = run_v23_stages(session, lines, exp_cfg, raw_for_time=raw_for_time, dry_run=True)
    _save_passthrough(
        session,  # type: ignore[arg-type]
        stages.payload,
        reason="dry_run_full_route" if not stages.early_exit else stages.early_reason,
        exp_cfg=exp_cfg,
        records=stages.records,
        trace_records=stages.trace_records,
        extracted_lines=stages.extracted_lines,
        block_boundaries=stages.block_boundaries,
        preliminary=False,
        dry_run=True,
    )
    return session


def _assembly_gap(sota_text: str, our_text: str) -> float:
    return abs(len(our_text) - len(sota_text)) / max(len(sota_text), 1)


@pytest.mark.parametrize("eval_id,sota_dir", SOTA_CASES)
def test_sota_stage_files_match(eval_id: str, sota_dir: Path):
    if not sota_dir.is_dir():
        pytest.skip(f"SOTA run missing: {sota_dir}")
    raw_path = DATA_RAW / f"{eval_id}.txt"
    if not raw_path.is_file():
        pytest.skip(f"eval raw missing: {raw_path}")

    session = _run_lg_dry(raw_path.read_text(encoding="utf-8"), eval_id)
    sota_asm = sota_dir / "intermediate" / "08_post_assembly.txt"
    ours_asm = session.intermediate_dir / "08_post_assembly.txt"
    if not sota_asm.is_file() or not ours_asm.is_file():
        pytest.skip("assembly artifact missing")
    sota_text = sota_asm.read_text(encoding="utf-8")
    our_text = ours_asm.read_text(encoding="utf-8")
    gap = _assembly_gap(sota_text, our_text)
    assert gap <= ASSEMBLY_TOLERANCE, (
        f"eval {eval_id} assembly drift: sota={len(sota_text)} ours={len(our_text)} gap={gap:.2%}"
    )


@pytest.mark.parametrize("eval_id,sota_dir", SOTA_CASES)
def test_experiment_cli_still_matches_sota(eval_id: str, sota_dir: Path):
    """Regression: run_compression_v023 dry-run stays within tolerance of SOTA."""
    if not sota_dir.is_dir():
        pytest.skip(f"SOTA run missing: {sota_dir}")
    exp_cfg = {
        **build_v23_full_pipe_baseline_v3_cfg(),
        "eval_id": eval_id,
        "warning_extract": False,
        "skip_warning_extract": True,
    }
    session = run_compression_v023(
        "v23_full_pipe_baseline_v3", exp_cfg, preliminary=False, dry_run=True
    )
    sota_asm = sota_dir / "intermediate" / "08_post_assembly.txt"
    ours_asm = session.intermediate_dir / "08_post_assembly.txt"
    if not sota_asm.is_file():
        pytest.skip("no sota assembly file")
    assert ours_asm.is_file()
    sota_text = sota_asm.read_text(encoding="utf-8")
    our_text = ours_asm.read_text(encoding="utf-8")
    gap = _assembly_gap(sota_text, our_text)
    assert gap <= ASSEMBLY_TOLERANCE, (
        f"experiment drift eval={eval_id}: sota={len(sota_text)} ours={len(our_text)} gap={gap:.2%}"
    )
