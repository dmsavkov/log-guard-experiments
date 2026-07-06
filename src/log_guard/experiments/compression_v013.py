"""v0.13: tri-phasic DRAIN deduplication experiments (no line deletion by default)."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.drain_dedup import build_drain_dedup_payload, stats_dict
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.session import ExperimentSession
from prompts import distiller_system


def _preprocess_lines(lines: list[str], exp_cfg: dict, session: ExperimentSession) -> list[str]:
    current = list(lines)
    if exp_cfg.get("temporal_strip", True):
        current, ts = temporal_strip_lines(current)
        session.record_phase("temporal_strip", asdict(ts))
    return current


def _build_payload(preprocessed: list[str], exp_cfg: dict, session: ExperimentSession) -> str:
    mode = exp_cfg.get("payload_mode", "clean_lines")

    if mode == "clean_lines":
        return "\n".join(preprocessed)

    if mode == "drain_dedup":
        payload, ds = build_drain_dedup_payload(
            preprocessed,
            exp_cfg,
            temporal_stripped=bool(exp_cfg.get("temporal_strip", True)),
            template_jaccard=exp_cfg.get("template_jaccard_threshold"),
            template_semantic=exp_cfg.get("template_semantic_threshold"),
            sequence_collapse=bool(exp_cfg.get("sequence_collapse", False)),
            max_pattern_len=int(exp_cfg.get("sequence_max_pattern_len", 3)),
        )
        session.record_phase("drain_dedup", stats_dict(ds))
        return payload

    raise ValueError(f"Unknown payload_mode={mode}")


def run_compression_v013(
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
        system=distiller_system,
        user_prefix=str(exp_cfg.get("user_prefix", "Distill the following log content:")),
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
