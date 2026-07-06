"""v0.17: full lexical masking, ghost projection, Lark dict sieve + fixed DRAIN RLE."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.dict_lark import format_lark_appendix, mask_dicts_lark, stats_dict as lark_stats_dict
from log_guard.preprocess.drain_dedup import build_drain_dedup_payload, stats_dict as drain_stats_dict
from log_guard.preprocess.ghost_projection import build_ghost_projection_payload
from log_guard.preprocess.lexical_mask import lexical_mask_lines, stats_dict as lexical_stats_dict
from log_guard.preprocess.temporal_strip import temporal_strip_lines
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


def _lexical_mask_lines(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    out, lx = lexical_mask_lines(
        lines,
        remove_all_numbers=bool(exp_cfg.get("lexical_remove_numbers")),
    )
    session.record_phase("lexical_mask", lexical_stats_dict(lx))
    return out


def _build_payload(preprocessed: list[str], exp_cfg: dict, session: ExperimentSession) -> str:
    mode = exp_cfg.get("payload_mode", "clean_lines")
    working = list(preprocessed)

    if exp_cfg.get("lark_dict_mask"):
        working, ls = mask_dicts_lark(working)
        session.record_phase("lark_dict", lark_stats_dict(ls))
        if ls.records:
            session.save_intermediate("lark_dict_appendix.txt", format_lark_appendix(ls.records))

    if mode == "clean_lines":
        if exp_cfg.get("lexical_mask"):
            working = _lexical_mask_lines(working, exp_cfg, session)
        return "\n".join(working)

    if mode == "ghost_projection":
        payload, ds, _ = build_ghost_projection_payload(
            working,
            exp_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            template_jaccard=exp_cfg.get("template_jaccard_threshold"),
            template_semantic=exp_cfg.get("template_semantic_threshold"),
            frequent_only_rle=bool(exp_cfg.get("frequent_only_rle", True)),
        )
        session.record_phase("ghost_projection", asdict(ds))
        return payload

    if mode == "drain_dedup":
        cluster_lines = working
        if exp_cfg.get("lexical_mask"):
            cluster_lines = _lexical_mask_lines(working, exp_cfg, session)
        payload, ds = build_drain_dedup_payload(
            cluster_lines,
            exp_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            template_jaccard=exp_cfg.get("template_jaccard_threshold"),
            template_semantic=exp_cfg.get("template_semantic_threshold"),
            sequence_collapse=bool(exp_cfg.get("sequence_collapse", False)),
            max_pattern_len=int(exp_cfg.get("sequence_max_pattern_len", 3)),
            frequent_only_rle=bool(exp_cfg.get("frequent_only_rle", True)),
        )
        session.record_phase("drain_dedup", drain_stats_dict(ds))
        return payload

    raise ValueError(f"Unknown payload_mode={mode}")


def run_compression_v017(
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
    payload = _build_payload(preprocessed, exp_cfg, session)

    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("{} payload: {} chars", exp_id, len(payload))

    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=str(exp_cfg.get("user_prefix", "Distill the following log content:")),
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
