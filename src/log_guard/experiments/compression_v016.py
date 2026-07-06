"""v0.16: character-level cleaning tracks (ANSI, arrays, whitespace, special chars)."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.char_clean import char_clean_lines, stats_dict as char_stats_dict
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.value_extract import extract_values, format_appendix, stats_dict as ve_stats_dict
from log_guard.session import ExperimentSession
from prompts import distiller_stream, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "stream": distiller_stream,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _char_clean_flags(exp_cfg: dict) -> dict:
    """Resolve char-clean stage flags from experiment config."""
    if not exp_cfg.get("char_clean"):
        return {}
    preset = exp_cfg.get("char_clean_preset")
    if preset == "simple":
        return {
            "ansi_control": True,
            "progress_mode": "collapse",
            "mask_arrays": True,
            "ws_tabs": True,
            "special_strip": False,
        }
    if preset == "full":
        return {
            "ansi_control": True,
            "progress_mode": "collapse",
            "mask_arrays": True,
            "ws_tabs": True,
            "special_strip": False,
        }
    if preset == "special":
        return {
            "ansi_control": True,
            "progress_mode": "collapse",
            "mask_arrays": True,
            "ws_tabs": True,
            "special_strip": True,
        }
    if preset == "special_extra":
        return {
            "ansi_control": True,
            "progress_mode": "collapse",
            "mask_arrays": True,
            "ws_tabs": True,
            "special_strip": True,
            "special_extra": True,
        }
    if preset == "special_nonum":
        return {
            "ansi_control": True,
            "progress_mode": "collapse",
            "mask_arrays": True,
            "ws_tabs": True,
            "special_strip": True,
            "special_extra": True,
            "strip_numbers": True,
        }
    return {
        "ansi_control": bool(exp_cfg.get("char_clean_ansi", False)),
        "progress_mode": exp_cfg.get("char_clean_progress"),
        "mask_arrays": bool(exp_cfg.get("char_clean_arrays", False)),
        "ws_tabs": bool(exp_cfg.get("char_clean_ws", False)),
        "special_strip": bool(exp_cfg.get("char_clean_special", False)),
    }


def _apply_char_clean(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    flags = _char_clean_flags(exp_cfg)
    if not flags:
        return lines
    out, stats = char_clean_lines(lines, **flags)
    session.record_phase("char_clean", char_stats_dict(stats))
    return out


def _apply_temporal_strip(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    if not exp_cfg.get("temporal_strip", False):
        return lines
    out, ts = temporal_strip_lines(lines)
    session.record_phase("temporal_strip", asdict(ts))
    return out


def _apply_value_extract(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    if not exp_cfg.get("value_extract"):
        return lines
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
    session.record_phase("value_extract", ve_stats_dict(stats))
    if stats.records:
        session.save_intermediate("value_appendix.txt", format_appendix(stats.records))
    return out


def run_compression_v016(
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

    # Pipeline order: ANSI/control → progress → arrays → temporal → value extract → ws/special
    # (ws_tabs and special_strip run inside char_clean; split passes when value_extract sits in middle)
    flags = _char_clean_flags(exp_cfg)
    if flags:
        pre_flags = {
            **flags,
            "ws_tabs": False,
            "special_strip": False,
            "special_extra": False,
            "strip_numbers": False,
        }
        lines, pre_stats = char_clean_lines(lines, **pre_flags)
        session.record_phase("char_clean_pre", char_stats_dict(pre_stats))
    else:
        pre_flags = None

    lines = _apply_temporal_strip(lines, exp_cfg, session)
    lines = _apply_value_extract(lines, exp_cfg, session)

    post_any = flags and (
        flags.get("ws_tabs")
        or flags.get("special_strip")
        or flags.get("special_extra")
        or flags.get("strip_numbers")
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
        lines, post_stats = char_clean_lines(lines, **post_flags)
        session.record_phase("char_clean_post", char_stats_dict(post_stats))

    payload = "\n".join(lines)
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
