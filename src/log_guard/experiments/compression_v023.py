"""v0.23: four-tier length routing with strict extract/LLM gating on top of v0.22 char pipe."""

from __future__ import annotations

from log_guard.experiments.compression_v021 import (
    _build_config,
    _finalize_distillation,
    _save_passthrough,
    load_lines,
)
from log_guard.pipeline.v23_runner import run_v23_stages
from log_guard.preprocess.pipe_config import allows_llm
from log_guard.session import ExperimentSession


def run_compression_v023(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, raw_for_time = load_lines(preliminary, exp_cfg)

    stages = run_v23_stages(
        session,
        lines,
        exp_cfg,
        raw_for_time=raw_for_time,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    force_llm = bool(exp_cfg.get("force_llm"))

    if stages.early_exit:
        _save_passthrough(
            session,
            stages.payload,
            reason=stages.early_reason,
            exp_cfg=exp_cfg,
            records=stages.records,
            trace_records=stages.trace_records,
            extracted_lines=stages.extracted_lines,
            block_boundaries=stages.block_boundaries,
            preliminary=preliminary,
            dry_run=dry_run,
        )
        return session

    if dry_run:
        _save_passthrough(
            session,
            stages.payload,
            reason="dry_run_full_route",
            exp_cfg=exp_cfg,
            records=stages.records,
            trace_records=stages.trace_records,
            extracted_lines=stages.extracted_lines,
            block_boundaries=stages.block_boundaries,
            preliminary=preliminary,
            dry_run=True,
        )
        return session

    if not allows_llm(stages.pipe_route, force_llm=force_llm):
        _save_passthrough(
            session,
            stages.payload,
            reason=f"length_route_{stages.pipe_route.value}",
            exp_cfg=exp_cfg,
            records=stages.records,
            trace_records=stages.trace_records,
            extracted_lines=stages.extracted_lines,
            block_boundaries=stages.block_boundaries,
            preliminary=preliminary,
            dry_run=False,
        )
        return session

    _finalize_distillation(
        session,
        exp_cfg=exp_cfg,
        payload=stages.payload,
        records=stages.records,
        trace_records=stages.trace_records,
        extracted_lines=stages.extracted_lines,
        block_boundaries=stages.block_boundaries,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
