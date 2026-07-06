"""v0.14: two-pass anomaly, stream prompt, patterns, len filter, DRAIN <MASK> RLE."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.drain_dedup import build_drain_dedup_payload, stats_dict
from log_guard.preprocess.line_len_filter import filter_long_lines
from log_guard.preprocess.pattern_rules import load_pattern_terms
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.twopass_anomaly import merge_twopass_anomalies
from log_guard.preprocess.warn_err import extract_warn_err
from log_guard.session import ExperimentSession
from prompts import distiller_stream, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "stream": distiller_stream,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _pattern_terms(exp_cfg: dict) -> list[str] | None:
    if not exp_cfg.get("use_pattern_file"):
        return None
    path = exp_cfg.get("pattern_file")
    terms = load_pattern_terms(path) if path else load_pattern_terms()
    return terms or None


def _apply_len_filter(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    max_len = exp_cfg.get("max_line_len")
    if not max_len:
        return lines
    out, stats = filter_long_lines(lines, max_len=int(max_len))
    session.record_phase("line_len_filter", asdict(stats))
    return out


def _preprocess_lines(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    current = _apply_len_filter(lines, exp_cfg, session)
    if exp_cfg.get("temporal_strip", True):
        current, ts = temporal_strip_lines(current)
        session.record_phase("temporal_strip", asdict(ts))
    return current


def _build_anomaly_prefix(
    raw_lines: list[str],
    filtered_lines: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> str | None:
    patterns = _pattern_terms(exp_cfg)
    ctx = int(exp_cfg.get("warn_err_context_window", 0))

    if exp_cfg.get("twopass_anomaly"):
        merged, stats = merge_twopass_anomalies(
            raw_lines,
            filtered_lines,
            normalize_signatures=bool(exp_cfg.get("warn_err_normalize", True)),
            context_window=ctx,
            extra_patterns=patterns,
        )
        session.record_phase("twopass_anomaly", asdict(stats))
        if not merged:
            return None
        return "## Anomalies (two-pass merge)\n" + "\n".join(merged)

    if exp_cfg.get("anomaly_extract"):
        compact, ws = extract_warn_err(
            filtered_lines,
            normalize_signatures=bool(exp_cfg.get("warn_err_normalize", True)),
            context_window=ctx,
            extra_patterns=patterns,
        )
        session.record_phase("warn_err", asdict(ws))
        if not compact:
            return None
        return "## Anomalies\n" + "\n".join(compact)

    return None


def _build_payload(preprocessed: list[str], exp_cfg: dict, session: ExperimentSession) -> str:
    mode = exp_cfg.get("payload_mode", "clean_lines")

    if mode == "clean_lines":
        body = "\n".join(preprocessed)
    elif mode == "drain_dedup":
        body, ds = build_drain_dedup_payload(
            preprocessed,
            exp_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            template_jaccard=exp_cfg.get("template_jaccard_threshold"),
            template_semantic=exp_cfg.get("template_semantic_threshold"),
            sequence_collapse=bool(exp_cfg.get("sequence_collapse", False)),
            max_pattern_len=int(exp_cfg.get("sequence_max_pattern_len", 3)),
        )
        session.record_phase("drain_dedup", stats_dict(ds))
    else:
        raise ValueError(f"Unknown payload_mode={mode}")

    return body


def run_compression_v014(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary, exp_cfg)
    raw_lines = _apply_len_filter(list(lines), exp_cfg, session)

    filtered = raw_lines
    if not exp_cfg.get("skip_filter", True):
        from log_guard.log_filter import filter_log_lines

        filtered, fs = filter_log_lines(raw_lines)
        session.record_phase("filter", asdict(fs))

    preprocessed = _preprocess_lines(filtered, exp_cfg, session)
    prefix = _build_anomaly_prefix(raw_lines, filtered, exp_cfg, session)
    body = _build_payload(preprocessed, exp_cfg, session)

    if prefix:
        payload = prefix + "\n\n---\n\n" + body
    else:
        payload = body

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
