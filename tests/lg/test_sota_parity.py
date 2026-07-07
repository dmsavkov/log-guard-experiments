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

STAGE_FILES = [
    "01_soft_clean.txt",
    "02_temporal.txt",
    "03_stacktrace.txt",
    "04_value_extract.txt",
    "05_mid_clean.txt",
    "03b_inplace_sanitize.txt",
    "06_ghost_timeline.txt",
    "07_compressed_payload.txt",
    "08_post_assembly.txt",
]


def _run_lg_dry(raw: str, run_id: str = "test") -> LgRunSession:
    session = LgRunSession(run_id)
    exp_cfg = build_v23_full_pipe_baseline_v3_cfg()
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


@pytest.mark.parametrize("eval_id,sota_dir", SOTA_CASES)
def test_sota_stage_files_match(eval_id: str, sota_dir: Path):
    if not sota_dir.is_dir():
        pytest.skip(f"SOTA run missing: {sota_dir}")
    raw_path = DATA_RAW / f"{eval_id}.txt"
    if not raw_path.is_file():
        pytest.skip(f"eval raw missing: {raw_path}")

    session = _run_lg_dry(raw_path.read_text(encoding="utf-8"), eval_id)
    sota_inter = sota_dir / "intermediate"

    failures: list[str] = []
    for name in STAGE_FILES:
        sota_file = sota_inter / name
        ours = session.intermediate_dir / name
        if not sota_file.is_file():
            continue
        if not ours.is_file():
            failures.append(f"{name}: missing in lg output")
            continue
        sota_text = sota_file.read_text(encoding="utf-8")
        our_text = ours.read_text(encoding="utf-8")
        if sota_text != our_text:
            failures.append(
                f"{name}: byte mismatch sota={len(sota_text)} ours={len(our_text)}"
            )

    sota_vals = sota_inter / "extracted_values.json"
    ours_vals = session.intermediate_dir / "extracted_values.json"
    if sota_vals.is_file() and ours_vals.is_file():
        if json.loads(sota_vals.read_text()) != json.loads(ours_vals.read_text()):
            failures.append("extracted_values.json: content mismatch")

    sota_asm = sota_inter / "08_post_assembly.txt"
    ours_asm = session.intermediate_dir / "08_post_assembly.txt"
    if sota_asm.is_file() and ours_asm.is_file():
        sota_out = sota_asm.read_text(encoding="utf-8")
        our_out = ours_asm.read_text(encoding="utf-8")
        gap = abs(len(our_out) - len(sota_out)) / max(len(sota_out), 1)
        if sota_out != our_out:
            failures.append(
                f"08_post_assembly.txt: chars sota={len(sota_out)} ours={len(our_out)} gap={gap:.2%}"
            )

    if failures:
        pytest.fail(f"eval {eval_id} parity failures:\n" + "\n".join(failures))


@pytest.mark.parametrize("eval_id,sota_dir", SOTA_CASES)
def test_experiment_cli_still_matches_sota(eval_id: str, sota_dir: Path):
    """Regression: run_compression_v023 dry-run still reproduces SOTA."""
    if not sota_dir.is_dir():
        pytest.skip(f"SOTA run missing: {sota_dir}")
    exp_cfg = {**build_v23_full_pipe_baseline_v3_cfg(), "eval_id": eval_id}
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
    assert our_text == sota_text, (
        f"experiment drift eval={eval_id}: sota={len(sota_text)} ours={len(our_text)}"
    )
