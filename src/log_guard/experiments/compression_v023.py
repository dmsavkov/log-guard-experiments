"""v0.23: four-tier length routing with strict extract/LLM gating on top of v0.22 char pipe."""

from __future__ import annotations

from dataclasses import asdict

from log_guard.experiments.compression_v021 import (
    _apply_stacktrace,
    _apply_value_extract,
    _build_config,
    _build_extract_payload,
    _finalize_distillation,
    _save_passthrough,
    load_lines,
)
from log_guard.experiments.compression_v022 import _apply_mid_clean, _apply_soft_clean
from log_guard.experiments.phase_snapshots import save_phase_lines
from log_guard.preprocess.block_chunk import chunk_line_boundaries
from log_guard.preprocess.ghost_projection import build_ghost_projection_payload
from log_guard.preprocess.inplace_sanitize import sanitize_lines_inplace
from log_guard.preprocess.pipe_config import (
    PipeRoute,
    allows_ghost,
    allows_llm,
    allows_trace,
    allows_value_extract,
    ghost_exp_cfg_for_route,
    needs_inplace_sanitize,
    route_v23,
)
from log_guard.preprocess.value_extract_v18 import finalize_records_for_blocks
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

    if not exp_cfg.get("skip_filter", True):
        from log_guard.log_filter import filter_log_lines

        lines, fs = filter_log_lines(lines)
        raw_for_time = list(lines)
        session.record_phase("filter", asdict(fs))

    if exp_cfg.get("skip_soft_clean"):
        save_phase_lines(session, "01_soft_clean.txt", lines)
    else:
        lines = _apply_soft_clean(lines, exp_cfg, session)
        if exp_cfg.get("chars_v22") and exp_cfg.get("v22_clean_prefix", True):
            save_phase_lines(session, "02_temporal.txt", lines)

    trace_records: list = []
    if allows_trace(exp_cfg):
        lines, trace_records = _apply_stacktrace(lines, exp_cfg, session)
    save_phase_lines(session, "03_stacktrace.txt", lines)

    route_char_count = sum(len(ln) for ln in lines)
    pipe_route = route_v23(route_char_count)
    force_ghost = bool(exp_cfg.get("force_ghost") or exp_cfg.get("force_ghost_all"))
    force_no_ghost = bool(exp_cfg.get("force_no_ghost"))
    force_kv = bool(exp_cfg.get("force_kv_extract"))
    force_llm = bool(exp_cfg.get("force_llm"))

    session.record_phase(
        "length_route",
        {
            "chars_after_trace": route_char_count,
            "route": pipe_route.value,
            "force_ghost": force_ghost,
            "force_no_ghost": force_no_ghost,
            "force_kv_extract": force_kv,
            "force_llm": force_llm,
        },
    )

    if pipe_route is PipeRoute.VERY_SHORT and not force_ghost and not force_llm:
        pass  # fall through to ghost (severe cluster mask), not passthrough

    run_extract = bool(exp_cfg.get("value_extract")) and allows_value_extract(
        pipe_route, force_kv_extract=force_kv
    )
    records: list = []
    extracted_lines = lines
    block_boundaries = None
    block_size = int(exp_cfg.get("block_size", 0))

    if run_extract:
        extracted_lines, records = _apply_value_extract(lines, exp_cfg, session)
        save_phase_lines(session, "04_value_extract.txt", extracted_lines)
        extracted_lines = _apply_mid_clean(extracted_lines, exp_cfg, session, post_extract=True)
        block_mode = str(exp_cfg.get("block_mode", "lines"))
        if block_size > 0 or block_mode in ("time", "chars"):
            block_boundaries = chunk_line_boundaries(
                len(extracted_lines),
                mode=block_mode,
                block_size=block_size or 300,
                block_time_sec=int(exp_cfg.get("block_time_sec", 3000)),
                block_char_budget=int(exp_cfg.get("block_char_budget", 20000)),
                lines=extracted_lines,
                raw_lines=raw_for_time if block_mode == "time" else None,
            )
        records = finalize_records_for_blocks(
            records,
            block_boundaries=block_boundaries,
            block_size=block_size or 300,
            total_lines=len(extracted_lines),
            exp_cfg=exp_cfg,
        )

    # Lark must see intact JSON/brackets; sanitize only after value extract.
    if needs_inplace_sanitize(pipe_route):
        target = extracted_lines if run_extract else lines
        sanitized, san_stats = sanitize_lines_inplace(target)
        session.record_phase("inplace_sanitize", san_stats)
        save_phase_lines(session, "03b_inplace_sanitize.txt", sanitized)
        if run_extract:
            extracted_lines = sanitized
        else:
            lines = sanitized
            extracted_lines = sanitized

    ghost_cfg = ghost_exp_cfg_for_route(exp_cfg, pipe_route)
    use_ghost = allows_ghost(pipe_route, force_ghost=force_ghost, force_no_ghost=force_no_ghost)

    if use_ghost:
        ghost_cfg = {
            **ghost_cfg,
            "drain_kv_merge": bool(exp_cfg.get("drain_kv_merge", True)) and run_extract,
        }
        payload, gs, drain_records = build_ghost_projection_payload(
            extracted_lines,
            ghost_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            frequent_only_rle=bool(exp_cfg.get("frequent_only_rle", True)),
        )
        if drain_records:
            from log_guard.preprocess.drain_kv_merge import merge_drain_records
            from log_guard.preprocess.value_extract_v18 import cap_hash_groups_for_exp
            from log_guard.preprocess.value_store import save_extracted_values_json

            records = merge_drain_records(records, drain_records)
            records = cap_hash_groups_for_exp(records, exp_cfg)
            save_extracted_values_json(session, records)
            session.record_phase("drain_kv_merge", {"records": len(drain_records)})
        session.record_phase("ghost_projection", asdict(gs))
        save_phase_lines(session, "06_ghost_timeline.txt", payload.splitlines())
        if not allows_llm(pipe_route, force_llm=force_llm):
            save_phase_lines(session, "07_compressed_payload.txt", payload.splitlines())
            _save_passthrough(
                session,
                payload,
                reason=f"length_route_{pipe_route.value}",
                exp_cfg=exp_cfg,
                records=records,
                trace_records=trace_records,
                extracted_lines=extracted_lines,
                block_boundaries=block_boundaries,
                preliminary=preliminary,
                dry_run=dry_run,
            )
            return session
    elif records:
        payload = _build_extract_payload(
            extracted_lines, records, exp_cfg, session, raw_for_time=raw_for_time
        )
    else:
        payload = "\n".join(extracted_lines)

    save_phase_lines(session, "07_compressed_payload.txt", payload.splitlines())

    if dry_run:
        _save_passthrough(
            session,
            payload,
            reason="dry_run_full_route",
            exp_cfg=exp_cfg,
            records=records,
            trace_records=trace_records,
            extracted_lines=extracted_lines,
            block_boundaries=block_boundaries,
            preliminary=preliminary,
            dry_run=True,
        )
        return session

    if not allows_llm(pipe_route, force_llm=force_llm):
        _save_passthrough(
            session,
            payload,
            reason=f"length_route_{pipe_route.value}",
            exp_cfg=exp_cfg,
            records=records,
            trace_records=trace_records,
            extracted_lines=extracted_lines,
            block_boundaries=block_boundaries,
            preliminary=preliminary,
            dry_run=False,
        )
        return session

    _finalize_distillation(
        session,
        exp_cfg=exp_cfg,
        payload=payload,
        records=records,
        trace_records=trace_records,
        extracted_lines=extracted_lines,
        block_boundaries=block_boundaries,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
