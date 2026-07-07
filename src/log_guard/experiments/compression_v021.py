"""v0.21: prior-validation total pipe — composes char clean, trace, extract, drain, stream_noun."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, _run_judge_only, load_lines
from log_guard.experiments.post_distill_assembly import assemble_output
from log_guard.experiments.compression_v016 import _char_clean_flags
from log_guard.experiments.compression_v017 import _build_payload as _build_drain_payload
from log_guard.experiments.phase_snapshots import save_phase_lines
from log_guard.preprocess.block_chunk import chunk_line_boundaries
from log_guard.preprocess.char_clean import char_clean_lines, stats_dict as char_stats_dict
from log_guard.preprocess.ghost_projection import build_ghost_projection_payload
from log_guard.preprocess.pipe_config import PipeRoute, route_after_soft_clean
from log_guard.preprocess.stacktrace_extract import extract_stacktraces, stats_dict as st_stats_dict
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.value_extract_v18 import extract_values_v18, stats_dict as ve_stats_dict
from log_guard.preprocess.value_paste import apply_paste_strategy, build_block_payload
from log_guard.preprocess.value_store import save_extracted_values_json
from log_guard.session import ExperimentSession
from log_guard.prompts_distill import distiller_stream_noun, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "stream_noun": distiller_stream_noun,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _apply_char_clean(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    flags = _char_clean_flags(exp_cfg)
    if not flags:
        return lines
    pre_flags = {
        **flags,
        "ws_tabs": False,
        "special_strip": False,
        "special_extra": False,
        "strip_numbers": False,
    }
    out, pre_stats = char_clean_lines(lines, **pre_flags)
    session.record_phase("char_clean_pre", char_stats_dict(pre_stats))
    post_any = any(
        flags.get(k)
        for k in ("ws_tabs", "special_strip", "special_extra", "strip_numbers")
    )
    if post_any:
        post_flags = {
            "ansi_control": False,
            "progress_mode": None,
            "mask_arrays": False,
            "ws_tabs": flags.get("ws_tabs", False),
            "special_strip": flags.get("special_strip", False),
            "special_extra": flags.get("special_extra", False),
            "strip_numbers": flags.get("strip_numbers", False),
        }
        out, post_stats = char_clean_lines(out, **post_flags)
        session.record_phase("char_clean_post", char_stats_dict(post_stats))
    return out


def _apply_temporal(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    if not exp_cfg.get("temporal_strip", True):
        return lines
    out, ts = temporal_strip_lines(lines)
    session.record_phase("temporal_strip", asdict(ts))
    return out


def _apply_stacktrace(
    lines: list[str], exp_cfg: dict, session: ExperimentSession
) -> tuple[list[str], list]:
    mode = exp_cfg.get("stacktrace_mode")
    if not mode:
        return lines, []
    out, stats = extract_stacktraces(
        lines,
        mode=str(mode),
        close_context=int(exp_cfg.get("stacktrace_close_context", 2)),
        hash_pointer=bool(exp_cfg.get("stacktrace_hash", False)),
        truncate_warnings=bool(exp_cfg.get("truncate_warnings", True)),
        warn_max_len=int(exp_cfg.get("warn_max_len", 60)),
        extended_patterns=bool(exp_cfg.get("stacktrace_extended_patterns", True)),
    )
    session.record_phase("stacktrace_extract", st_stats_dict(stats))
    if stats.records:
        save_extracted_values_json(session, stats.records)
    return out, list(stats.records)


def _apply_value_extract(
    lines: list[str], exp_cfg: dict, session: ExperimentSession
) -> tuple[list[str], list]:
    if not exp_cfg.get("value_extract"):
        return lines, []
    out, stats = extract_values_v18(lines, exp_cfg)
    session.record_phase("value_extract", ve_stats_dict(stats))
    if stats.records:
        save_extracted_values_json(session, stats.records)
    return out, stats.records


def _build_extract_payload(
    lines: list[str],
    records: list,
    exp_cfg: dict,
    session: ExperimentSession,
    *,
    raw_for_time: list[str],
) -> str:
    block_size = int(exp_cfg.get("block_size", 0))
    block_mode = str(exp_cfg.get("block_mode", "lines"))
    pointer_format = str(exp_cfg.get("pointer_format", "hash"))
    merge_block_hashes = bool(exp_cfg.get("merge_block_hashes", False))

    block_boundaries: list[tuple[int, int]] | None = None
    if block_size > 0 or block_mode in ("time", "chars"):
        block_boundaries = chunk_line_boundaries(
            len(lines),
            mode=block_mode,
            block_size=block_size or 300,
            block_time_sec=int(exp_cfg.get("block_time_sec", 3000)),
            block_char_budget=int(exp_cfg.get("block_char_budget", 20000)),
            lines=lines,
            raw_lines=raw_for_time if block_mode == "time" else None,
        )
        session.record_phase("block_boundaries", {"mode": block_mode, "chunks": block_boundaries})

    if block_size > 0 or block_boundaries:
        return build_block_payload(
            lines,
            records,
            block_size=block_size or 300,
            block_boundaries=block_boundaries,
            short_hash=bool(exp_cfg.get("short_hash", False)),
            pointer_format=pointer_format,
            merge_block_hashes=merge_block_hashes,
            include_pointers=bool(exp_cfg.get("include_block_pointers", False)),
        )
    return "\n".join(lines)


def _build_user_prefix(exp_cfg: dict) -> str:
    user_prefix = str(exp_cfg.get("user_prefix", "Distill the following log content:"))
    if exp_cfg.get("preserve_trace_markers"):
        user_prefix += (
            " Preserve [T#] trace markers exactly as they appear in the payload;"
            " do not expand or duplicate trace detail — only keep the [T#] tag."
        )
    if exp_cfg.get("ignore_hash_prompt"):
        user_prefix += (
            " Ignore [HASH_...], [H#...], [Ref N], and [#N] markers in the payload;"
            " do not mention them in your summary."
        )
    elif exp_cfg.get("value_extract"):
        user_prefix += (
            " When documenting parameters or config values, reuse [HASH_...] / [H#...] /"
            " [Ref N] / [#N] pointers from the payload."
        )
    if exp_cfg.get("paste_strategy") == "block_heading_params":
        user_prefix += " Structure the summary using ### Block 1, ### Block 2, ... section headers."
    return user_prefix


def _assembly_kwargs(
    exp_cfg: dict,
    *,
    records: list,
    trace_records: list,
    extracted_lines: list[str],
    block_boundaries: list[tuple[int, int]] | None,
) -> dict:
    block_size = int(exp_cfg.get("block_size", 0))
    effective_block_size = block_size or (block_boundaries[0][1] if block_boundaries else 0)
    paste_strategy = str(exp_cfg.get("paste_strategy", "pointer"))
    if exp_cfg.get("minimal_pointer"):
        paste_strategy = "minimal_keys"
    return {
        "records": records,
        "trace_records": trace_records,
        "paste_strategy": paste_strategy,
        "total_lines": len(extracted_lines),
        "block_size": effective_block_size,
        "short_hash": bool(exp_cfg.get("short_hash", False)),
        "pointer_format": str(exp_cfg.get("pointer_format", "hash")),
        "block_boundaries": block_boundaries,
        "merge_block_hashes": bool(
            exp_cfg.get(
                "merge_block_hashes",
                paste_strategy == "block_heading_params",
            )
        ),
    }


def _finalize_distillation(
    session: ExperimentSession,
    *,
    exp_cfg: dict,
    payload: str,
    records: list,
    trace_records: list,
    extracted_lines: list[str],
    block_boundaries: list[tuple[int, int]] | None,
    preliminary: bool,
    dry_run: bool,
) -> None:
    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("payload: {} chars", len(payload))

    asm = _assembly_kwargs(
        exp_cfg,
        records=records,
        trace_records=trace_records,
        extracted_lines=extracted_lines,
        block_boundaries=block_boundaries,
    )

    def _post_distill(text: str) -> str:
        return assemble_output(text, **asm)

    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=_build_user_prefix(exp_cfg),
        preliminary=preliminary,
        dry_run=dry_run,
        post_distill_fn=_post_distill,
    )


def _save_passthrough(
    session: ExperimentSession,
    payload: str,
    *,
    reason: str,
    exp_cfg: dict,
    records: list | None = None,
    trace_records: list | None = None,
    extracted_lines: list[str] | None = None,
    block_boundaries: list[tuple[int, int]] | None = None,
    preliminary: bool = False,
    dry_run: bool = False,
) -> None:
    asm = _assembly_kwargs(
        exp_cfg,
        records=records or [],
        trace_records=trace_records or [],
        extracted_lines=extracted_lines or payload.splitlines(),
        block_boundaries=block_boundaries,
    )
    assembled = assemble_output(payload, **asm)
    session.save_intermediate("compressed_payload.txt", payload)
    session.save_intermediate("08_post_assembly.txt", assembled)
    session.save_distillation(assembled)
    session.record_phase("distill", {"skipped": True, "reason": reason, "output_chars": len(assembled)})
    _run_judge_only(
        session,
        exp_cfg=exp_cfg,
        distillation_text=assembled,
        preliminary=preliminary,
        dry_run=dry_run,
        skip_reason=reason,
    )


def run_compression_v021(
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

    lines = _apply_char_clean(lines, exp_cfg, session)
    save_phase_lines(session, "01_soft_clean.txt", lines)
    lines = _apply_temporal(lines, exp_cfg, session)
    save_phase_lines(session, "02_temporal.txt", lines)

    soft_char_count = sum(len(ln) for ln in lines)
    pipe_route = route_after_soft_clean(soft_char_count)
    if exp_cfg.get("length_route"):
        session.record_phase(
            "length_route",
            {"chars_after_soft": soft_char_count, "route": pipe_route.value},
        )

    if exp_cfg.get("length_route") and pipe_route is PipeRoute.STOP:
        payload = "\n".join(lines)
        save_phase_lines(session, "07_compressed_payload.txt", lines)
        _save_passthrough(
            session,
            payload,
            reason="length_route_stop",
            exp_cfg=exp_cfg,
            trace_records=trace_records,
            extracted_lines=lines,
            preliminary=preliminary,
            dry_run=dry_run,
        )
        return session

    lines, trace_records = _apply_stacktrace(lines, exp_cfg, session)
    save_phase_lines(session, "03_stacktrace.txt", lines)

    run_extract = bool(exp_cfg.get("value_extract")) and (
        not exp_cfg.get("length_route") or pipe_route is PipeRoute.FULL
    )
    records: list = []
    extracted_lines = lines
    block_boundaries = None
    if run_extract:
        extracted_lines, records = _apply_value_extract(lines, exp_cfg, session)
        save_phase_lines(session, "04_value_extract.txt", extracted_lines)
        block_size = int(exp_cfg.get("block_size", 0))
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

    use_ghost = bool(exp_cfg.get("payload_mode") == "ghost_projection") or (
        exp_cfg.get("length_route") and pipe_route is PipeRoute.GHOST_ONLY
    )
    ghost_after_extract = use_ghost and run_extract

    if ghost_after_extract:
        ghost_cfg = {
            **exp_cfg,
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

            records = merge_drain_records(records, drain_records)
            records = cap_hash_groups_for_exp(records, exp_cfg)
            save_extracted_values_json(session, records)
            session.record_phase("drain_kv_merge", {"records": len(drain_records)})
        session.record_phase("ghost_projection", asdict(gs))
        save_phase_lines(session, "06_ghost_timeline.txt", payload.splitlines())
    elif use_ghost:
        payload, gs, _drain_records = build_ghost_projection_payload(
            extracted_lines,
            exp_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            frequent_only_rle=bool(exp_cfg.get("frequent_only_rle", True)),
        )
        session.record_phase("ghost_projection", asdict(gs))
        save_phase_lines(session, "06_ghost_timeline.txt", payload.splitlines())
        if exp_cfg.get("length_route") and pipe_route is PipeRoute.GHOST_ONLY:
            save_phase_lines(session, "07_compressed_payload.txt", payload.splitlines())
            _save_passthrough(
                session,
                payload,
                reason="length_route_ghost_only",
                exp_cfg=exp_cfg,
                records=records,
                trace_records=trace_records,
                extracted_lines=extracted_lines,
                block_boundaries=block_boundaries,
                preliminary=preliminary,
                dry_run=dry_run,
            )
            return session
    elif exp_cfg.get("payload_mode") == "drain_dedup":
        payload = _build_drain_payload(extracted_lines, exp_cfg, session)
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
