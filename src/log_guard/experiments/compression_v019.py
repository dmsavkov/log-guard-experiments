"""v0.19: stack trace error capturing experiments on stacktraces.txt."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.experiments.compression_v016 import _char_clean_flags
from log_guard.experiments.compression_v017 import _build_payload as _build_drain_payload
from log_guard.preprocess.char_clean import char_clean_lines, stats_dict as char_stats_dict
from log_guard.preprocess.stacktrace_extract import extract_stacktraces, stats_dict as st_stats_dict
from log_guard.preprocess.stacktrace_lexical import mask_stacktrace_lines
from log_guard.preprocess.value_store import save_extracted_values_json
from log_guard.session import ExperimentSession
from prompts import distiller_schema_trace, distiller_stream, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "stream": distiller_stream,
    "schema_trace": distiller_schema_trace,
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
    post_any = (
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
        out, post_stats = char_clean_lines(out, **post_flags)
        session.record_phase("char_clean_post", char_stats_dict(post_stats))
    return out


def _apply_stack_extract(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    mode = exp_cfg.get("stacktrace_mode")
    if not mode:
        return lines
    out, stats = extract_stacktraces(
        lines,
        mode=str(mode),
        close_context=int(exp_cfg.get("stacktrace_close_context", 2)),
        hash_pointer=bool(exp_cfg.get("stacktrace_hash", False)),
        truncate_warnings=bool(exp_cfg.get("truncate_warnings", True)),
        warn_max_len=int(exp_cfg.get("warn_max_len", 60)),
        extended_patterns=bool(exp_cfg.get("stacktrace_extended_patterns", False)),
    )
    session.record_phase("stacktrace_extract", st_stats_dict(stats))
    if stats.records:
        save_extracted_values_json(session, stats.records)
    return out


def _apply_stack_lexical(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    if not exp_cfg.get("stacktrace_lexical"):
        return lines
    out = mask_stacktrace_lines(lines)
    session.record_phase(
        "stacktrace_lexical",
        {"input_lines": len(lines), "output_lines": len(out)},
    )
    return out


def _build_payload(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> str:
    if exp_cfg.get("payload_mode") == "ghost_projection":
        return _build_drain_payload(lines, exp_cfg, session)
    return "\n".join(lines)


def _passthrough_distill_and_judge(
    session: ExperimentSession,
    *,
    exp_cfg: dict,
    payload: str,
    preliminary: bool,
    dry_run: bool,
) -> None:
    """Skip LLM distillation — payload is already the final structured output."""
    from log_guard.eval.dataset_tags import apply_dataset_tags
    from log_guard.eval.judge import run_judge
    from log_guard.experiments.common import resolve_eval_paths
    from log_guard.genai import DEFAULT_JUDGE_MODEL
    from log_guard.log_prep import load_gold

    if dry_run:
        logger.info("DRY RUN — passthrough distill {} chars, judge skipped={}", len(payload), exp_cfg.get("skip_judge"))
        session.record_phase("distill", {"dry_run": True, "passthrough": True, "input_chars": len(payload)})
        session.record_phase("judge", {"dry_run": True})
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    session.save_distillation(payload)
    session.record_phase(
        "distill",
        {"passthrough": True, "output_chars": len(payload)},
    )

    if exp_cfg.get("skip_judge"):
        session.record_phase("judge", {"skipped": True})
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    _, gold_path = resolve_eval_paths(session.config)
    gold = load_gold(gold_path)
    max_retries = 3 if preliminary else 25
    run_judge(
        session,
        gold_text=gold,
        distillation_text=payload,
        model=exp_cfg.get("judge_model"),
        max_retries=max_retries,
        thinking_level=exp_cfg.get("judge_thinking_level"),
    )
    apply_dataset_tags(session.metrics, session.config)
    session.flush_metrics()


def run_compression_v019(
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

    lines = _apply_char_clean(lines, exp_cfg, session)
    lines = _apply_stack_extract(lines, exp_cfg, session)
    lines = _apply_stack_lexical(lines, exp_cfg, session)

    payload = _build_payload(lines, exp_cfg, session)
    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("{} payload: {} chars", exp_id, len(payload))

    if exp_cfg.get("skip_distill"):
        _passthrough_distill_and_judge(
            session,
            exp_cfg=exp_cfg,
            payload=payload,
            preliminary=preliminary,
            dry_run=dry_run,
        )
        return session

    user_prefix = str(exp_cfg.get("user_prefix", "Distill the following log content:"))
    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=user_prefix,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
