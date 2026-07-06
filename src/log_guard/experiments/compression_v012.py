"""v0.12: chronological inline drain, count-based dedup, temporal strip, traceback preserve."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.experiments.compression_v06 import (
    _apply_payload_postprocess,
    _compact_drain_payload,
    _extract_warn_err_cfg,
)
from log_guard.experiments.drain import mine_drain, save_drain_artifacts
from log_guard.log_filter import filter_log_lines, is_priority_line
from log_guard.preprocess.dedup import global_dedup_lines
from log_guard.preprocess.dedup_counts import consecutive_collapse_lines, global_dedup_count_lines
from log_guard.preprocess.inline_drain import assign_line_clusters, build_inline_drain_timeline
from log_guard.preprocess.masking import mask_lines
from log_guard.preprocess.signature_only import signature_only
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.traceback_preserve import preserve_traceback_blocks
from log_guard.session import ExperimentSession
from prompts import distiller_chrono_steps, distiller_system

_PROMPTS = {
    "default": distiller_system,
    "chrono": distiller_chrono_steps,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _apply_preprocess_funnel(
    lines: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> list[str]:
    stages = exp_cfg.get("preprocess_stages", [])
    current = list(lines)
    for stage in stages:
        if stage == "temporal_strip":
            current, ts = temporal_strip_lines(current)
            session.record_phase("temporal_strip", asdict(ts))
        elif stage == "traceback_preserve":
            current, tbs = preserve_traceback_blocks(
                current,
                context_before=int(exp_cfg.get("traceback_context_before", 0)),
                context_after=int(exp_cfg.get("traceback_context_after", 3)),
            )
            session.record_phase("traceback_preserve", asdict(tbs))
        elif stage == "signature_only":
            current, ss = signature_only(current)
            session.record_phase("signature_only", asdict(ss))
        elif stage == "mask":
            current, ms = mask_lines(current)
            session.record_phase("mask", asdict(ms))
        elif stage == "global_dedup":
            current, ds = global_dedup_lines(
                current,
                threshold=float(exp_cfg.get("dedup_threshold", 0.85)),
            )
            session.record_phase("global_dedup", asdict(ds))
        elif stage == "dedup_counts":
            current, ds = global_dedup_count_lines(
                current,
                threshold=float(exp_cfg.get("dedup_threshold", 0.85)),
            )
            session.record_phase("dedup_counts", asdict(ds))
        elif stage == "consecutive_collapse":
            current, merged = consecutive_collapse_lines(current)
            session.record_phase("consecutive_collapse", {"merged": merged})
        else:
            logger.warning("Unknown preprocess stage: {}", stage)
    return current


def _build_inline_drain_payload(
    preprocessed: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> str:
    compact = _extract_warn_err_cfg(exp_cfg, preprocessed, session)
    timeline, id_stats = build_inline_drain_timeline(
        preprocessed,
        exp_cfg,
        rare_max_count=int(exp_cfg.get("inline_rare_max_count", 2)),
        always_emit_rare=bool(exp_cfg.get("inline_emit_rare", True)),
    )
    session.record_phase("inline_drain", asdict(id_stats))

    parts = ["## WARN/ERR/ANOMALIES (compact)", *compact, "", "## Chronological Timeline", *timeline]

    tail_n = int(exp_cfg.get("drain_tail_n", 0))
    if tail_n > 0:
        _, clusters = assign_line_clusters(preprocessed, exp_cfg)
        rare_sorted = sorted(
            ((info["count"], cid, info) for cid, info in clusters.items()),
            key=lambda x: (x[0], x[1]),
        )
        parts.extend(["", f"## Drain Long Tail (rarest, up to {tail_n})"])
        for cnt, cid, info in rare_sorted[:tail_n]:
            tpl = info["template"].replace("<:*:>", "<MASK>")
            parts.append(f"- id={cid} count={cnt} tpl={tpl}")
            for sample in info["samples"][:1]:
                parts.append(f"  sample: {sample}")

    return "\n".join(parts)


def _build_standard_payload(
    preprocessed: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> str:
    payload_mode = exp_cfg.get("payload_mode", "warn_err_plus_drain")
    include_drain = bool(exp_cfg.get("include_drain", True))

    if payload_mode in ("inline_chrono_drain", "warn_err_plus_inline_drain"):
        return _build_inline_drain_payload(preprocessed, exp_cfg, session)

    if payload_mode == "warn_err_plus_drain":
        compact = _extract_warn_err_cfg(exp_cfg, preprocessed, session)
        parts = ["## WARN/ERR/METRICS (compact)", *compact]
        if include_drain:
            _, clusters = mine_drain(preprocessed, exp_cfg)
            save_drain_artifacts(session, clusters)
            drain = _compact_drain_payload(
                preprocessed,
                clusters,
                top_n=int(exp_cfg.get("drain_top_n", 20)),
                tail_n=int(exp_cfg.get("drain_tail_n", 0)),
                include_samples=bool(exp_cfg.get("drain_include_samples", False)),
                include_samples_priority_only=bool(
                    exp_cfg.get("drain_include_samples_priority_only", False)
                ),
                include_error_lines=False,
                manifest_lines=0,
            )
            parts.extend(["", drain])
        return "\n".join(parts)

    raise ValueError(f"Unknown payload_mode={payload_mode}")


def run_compression_v012(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)

    anomaly_first: list[str] = []
    if exp_cfg.get("anomaly_first"):
        anomaly_first = _extract_warn_err_cfg(exp_cfg, lines, session)

    filtered, fs = filter_log_lines(lines)
    session.record_phase("filter", asdict(fs))

    preprocessed = _apply_preprocess_funnel(filtered, exp_cfg, session)
    manifest_lines = int(exp_cfg.get("manifest_lines", 0))

    payload = _build_standard_payload(preprocessed, exp_cfg, session)
    payload = _apply_payload_postprocess(payload, filtered=filtered, exp_cfg=exp_cfg, session=session)

    if anomaly_first and exp_cfg.get("anomaly_first"):
        prefix = "## Pre-filter Anomalies\n" + "\n".join(anomaly_first)
        payload = prefix + "\n\n---\n\n" + payload

    if manifest_lines > 0:
        payload = "## Manifest (first lines)\n" + "\n".join(lines[:manifest_lines]) + "\n\n" + payload

    if exp_cfg.get("append_priority_lines", False):
        priority = [ln for ln in lines if is_priority_line(ln)]
        session.record_phase("priority_appendix", {"n_lines": len(priority)})
        if priority:
            payload = payload + "\n\n---\n\n## Priority Appendix (verbatim)\n" + "\n".join(priority)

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
