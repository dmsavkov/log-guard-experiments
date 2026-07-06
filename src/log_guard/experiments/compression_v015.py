"""v0.15: generic value extraction, in-place hashing, post-distill paste strategies."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.value_extract import extract_values, format_appendix, stats_dict
from log_guard.preprocess.value_paste import add_line_numbers, apply_paste_strategy
from log_guard.session import ExperimentSession
from prompts import distiller_stream, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "stream": distiller_stream,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _preprocess_lines(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    current = list(lines)
    if exp_cfg.get("temporal_strip", True):
        current, ts = temporal_strip_lines(current)
        session.record_phase("temporal_strip", asdict(ts))
    return current


def _apply_value_extract(
    lines: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> tuple[list[str], list]:
    if not exp_cfg.get("value_extract"):
        return lines, []

    out, stats = extract_values(
        lines,
        enable_kv=bool(exp_cfg.get("extract_kv")),
        enable_dict=bool(exp_cfg.get("extract_dict")),
        enable_tensor=bool(exp_cfg.get("extract_tensor")),
        enable_entropy=bool(exp_cfg.get("extract_entropy")),
        hash_mode=str(exp_cfg.get("hash_mode", "inplace")),
        min_line_len=int(exp_cfg.get("min_hash_line_len", 80)),
        keep_rare=bool(exp_cfg.get("keep_rare")),
        keep_ml_keywords=bool(exp_cfg.get("keep_ml_keywords")),
    )
    session.record_phase("value_extract", stats_dict(stats))
    if stats.records:
        session.save_intermediate("value_appendix.txt", format_appendix(stats.records))
    return out, stats.records


def run_compression_v015(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary, exp_cfg)

    if not exp_cfg.get("skip_filter", True):
        from log_guard.log_filter import filter_log_lines

        lines, fs = filter_log_lines(lines)
        session.record_phase("filter", asdict(fs))

    preprocessed = _preprocess_lines(lines, exp_cfg, session)
    extracted_lines, records = _apply_value_extract(preprocessed, exp_cfg, session)

    payload_lines = extracted_lines
    if exp_cfg.get("line_number_payload"):
        payload = add_line_numbers(payload_lines)
    else:
        payload = "\n".join(payload_lines)

    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("{} payload: {} chars ({} hash records)", exp_id, len(payload), len(records))

    paste_strategy = str(exp_cfg.get("paste_strategy", "none"))
    total_lines = len(extracted_lines)

    def _post_distill(text: str) -> str:
        return apply_paste_strategy(
            text,
            records,
            paste_strategy,
            total_lines=total_lines,
        )

    user_prefix = str(exp_cfg.get("user_prefix", "Distill the following log content:"))
    if exp_cfg.get("hash_mode") == "pointer":
        user_prefix += (
            " Preserve any [HASH_...] pointers exactly where they appear; do not remove them."
        )
    if exp_cfg.get("line_number_payload") and exp_cfg.get("paste_strategy") == "line_anchor":
        user_prefix += (
            " Prefix each event with its source line range when possible (e.g. [Lines 10-50])."
        )

    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=user_prefix,
        preliminary=preliminary,
        dry_run=dry_run,
        post_distill_fn=_post_distill if paste_strategy != "none" else None,
    )
    return session
