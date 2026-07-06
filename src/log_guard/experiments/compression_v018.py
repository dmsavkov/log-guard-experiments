"""v0.18: exhaustive value extraction + pointer paste (extends v0.15)."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.block_chunk import chunk_line_boundaries
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.value_extract_v18 import extract_values_v18, stats_dict
from log_guard.preprocess.value_paste import apply_paste_strategy, build_block_payload
from log_guard.preprocess.value_store import save_extracted_values_json
from log_guard.session import ExperimentSession
from prompts import (
    distiller_block_stream,
    distiller_block_stream_instructed,
    distiller_block_stream_noun,
    distiller_block_stream_redacted,
    distiller_stream,
    distiller_stream_noun,
    distiller_stream_noun_instructed,
    distiller_stream_noun_summary,
    distiller_system,
)

_PROMPTS = {
    "default": distiller_system,
    "stream": distiller_stream,
    "stream_noun": distiller_stream_noun,
    "stream_noun_instructed": distiller_stream_noun_instructed,
    "stream_noun_summary": distiller_stream_noun_summary,
    "block_stream": distiller_block_stream,
    "block_stream_instructed": distiller_block_stream_instructed,
    "block_stream_redacted": distiller_block_stream_redacted,
    "block_stream_noun": distiller_block_stream_noun,
}

_BLOCK_ANCHOR_STRATEGIES = frozenset(
    {"line_anchor_block", "available_params_block", "block_heading_params"}
)
_LINE_ANCHOR_STRATEGIES = frozenset(
    {"line_anchor", "line_anchor_block", "available_params_block", "block_heading_params"}
)


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _build_user_prefix(exp_cfg: dict, *, paste_strategy: str, block_size: int) -> str:
    user_prefix = str(exp_cfg.get("user_prefix", "Distill the following log content:"))

    if exp_cfg.get("ignore_hash_prompt"):
        user_prefix += (
            " Ignore [HASH_...], [H#...], [Ref N], and [#N] markers in the payload;"
            " do not mention them in your summary."
        )
        if paste_strategy == "block_heading_params":
            return user_prefix
        if block_size > 0 and paste_strategy in _BLOCK_ANCHOR_STRATEGIES:
            user_prefix += (
                f" Structure the summary chronologically using [Block N-M]"
                f" ({block_size}-line blocks in the payload)."
            )
        return user_prefix

    user_prefix += (
        " When documenting parameters or config values, reuse [HASH_...] / [H#...] /"
        " [Ref N] / [#N] pointers from the payload."
    )

    if paste_strategy == "block_heading_params" and block_size > 0:
        user_prefix += (
            f" Structure the summary using ### Block 1, ### Block 2, ..."
            f" ({block_size}-line sections)."
        )
    elif paste_strategy == "line_anchor_block" and block_size > 0:
        user_prefix += (
            f" Structure the summary chronologically using [Block N-M]"
            f" ({block_size}-line blocks in the payload)."
        )
    elif paste_strategy == "line_anchor":
        user_prefix += " Prefix chronological events with original line ranges [Lines N-M]."

    if paste_strategy == "minimal_keys":
        user_prefix += " Minimal pointers get key hints appended automatically after distillation."
    return user_prefix


def _preprocess_lines(lines: list[str], exp_cfg: dict, session) -> list[str]:
    current = list(lines)
    if exp_cfg.get("temporal_strip", True):
        current, ts = temporal_strip_lines(current)
        session.record_phase("temporal_strip", asdict(ts))
    return current


def _apply_extract(lines: list[str], exp_cfg: dict, session) -> tuple[list[str], list]:
    if not exp_cfg.get("value_extract"):
        return lines, []
    out, stats = extract_values_v18(lines, exp_cfg)
    session.record_phase("value_extract", stats_dict(stats))
    if stats.records:
        save_extracted_values_json(session, stats.records)
    return out, stats.records


def run_compression_v018(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary, exp_cfg)
    raw_for_time = list(lines)

    if not exp_cfg.get("skip_filter", True):
        from log_guard.log_filter import filter_log_lines

        lines, fs = filter_log_lines(lines)
        raw_for_time = list(lines)
        session.record_phase("filter", asdict(fs))

    preprocessed = _preprocess_lines(lines, exp_cfg, session)
    extracted_lines, records = _apply_extract(preprocessed, exp_cfg, session)

    block_size = int(exp_cfg.get("block_size", 0))
    block_mode = str(exp_cfg.get("block_mode", "lines"))
    pointer_format = str(exp_cfg.get("pointer_format", "hash"))
    merge_block_hashes = bool(exp_cfg.get("merge_block_hashes", False))
    paste_strategy = str(exp_cfg.get("paste_strategy", "pointer"))
    if exp_cfg.get("minimal_pointer"):
        paste_strategy = "minimal_keys"

    block_boundaries: list[tuple[int, int]] | None = None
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
        session.record_phase("block_boundaries", {"mode": block_mode, "chunks": block_boundaries})

    payload_include_pointers = (
        (block_size > 0 or block_boundaries)
        and not exp_cfg.get("ignore_hash_prompt")
        and paste_strategy in _LINE_ANCHOR_STRATEGIES
        and paste_strategy != "block_heading_params"
    )

    if block_size > 0 or block_boundaries:
        payload = build_block_payload(
            extracted_lines,
            records,
            block_size=block_size or 300,
            block_boundaries=block_boundaries,
            short_hash=bool(exp_cfg.get("short_hash", False)),
            pointer_format=pointer_format,
            merge_block_hashes=merge_block_hashes,
            include_pointers=payload_include_pointers,
        )
    else:
        payload = "\n".join(extracted_lines)

    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("{} payload: {} chars ({} records)", exp_id, len(payload), len(records))

    effective_block_size = block_size or (block_boundaries[0][1] if block_boundaries else 0)

    def _post_distill(text: str) -> str:
        return apply_paste_strategy(
            text,
            records,
            paste_strategy,
            total_lines=len(extracted_lines),
            block_size=effective_block_size,
            short_hash=bool(exp_cfg.get("short_hash", False)),
            pointer_format=pointer_format,
            merge_block_hashes=merge_block_hashes,
            block_boundaries=block_boundaries,
        )

    user_prefix = _build_user_prefix(
        exp_cfg, paste_strategy=paste_strategy, block_size=effective_block_size
    )

    use_post = records and paste_strategy not in ("none",)
    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=user_prefix,
        preliminary=preliminary,
        dry_run=dry_run,
        post_distill_fn=_post_distill if use_post else None,
    )
    return session
