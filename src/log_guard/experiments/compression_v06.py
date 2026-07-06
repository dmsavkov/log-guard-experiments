"""v0.6+: Gemini-only cost cutting via compact deterministic payloads."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.experiments.drain import mine_drain, save_drain_artifacts
from log_guard.log_filter import filter_log_lines, is_priority_line
from log_guard.log_prep import extract_error_lines
from log_guard.preprocess.dedup import global_dedup_lines
from log_guard.preprocess.facts_extract import extract_facts
from log_guard.preprocess.line_index import build_indexed_payload
from log_guard.preprocess.masking import mask_lines
from log_guard.preprocess.payload_strip import strip_punctuation_payload
from log_guard.preprocess.signature_only import signature_only
from log_guard.preprocess.warn_err import extract_warn_err
from log_guard.preprocess.word_vocab import encode_word_vocab
from log_guard.session import ExperimentSession
from prompts import (
    distiller_compact,
    distiller_concise_formal,
    distiller_facts_polish,
    distiller_fewshot,
    distiller_minimal,
    distiller_polish_only,
    distiller_ref_index,
    distiller_structured,
    distiller_system,
    distiller_ultra_compact,
    distiller_yaml,
)

_V09_FUNNEL = ["signature_only", "mask", "global_dedup"]

_PROMPTS = {
    "default": distiller_system,
    "compact": distiller_compact,
    "minimal": distiller_minimal,
    "ultra": distiller_ultra_compact,
    "structured": distiller_structured,
    "polish": distiller_polish_only,
    "facts_polish": distiller_facts_polish,
    "concise_formal": distiller_concise_formal,
    "ref_index": distiller_ref_index,
    "fewshot": distiller_fewshot,
    "yaml": distiller_yaml,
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
        if stage == "signature_only":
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
        else:
            logger.warning("Unknown preprocess stage: {}", stage)
    return current


def _extract_warn_err_cfg(exp_cfg: dict, lines: list[str], session: ExperimentSession) -> list[str]:
    compact, ws = extract_warn_err(
        lines,
        normalize_signatures=bool(exp_cfg.get("warn_err_normalize", False)),
        traceback_context=int(exp_cfg.get("traceback_context", 0)),
        context_window=int(exp_cfg.get("warn_err_context_window", 0)),
    )
    session.record_phase("warn_err", asdict(ws))
    return compact


def _compact_drain_payload(
    lines: list[str],
    clusters: dict[int, dict],
    *,
    top_n: int,
    tail_n: int,
    include_samples: bool,
    include_samples_priority_only: bool,
    include_error_lines: bool,
    manifest_lines: int,
) -> str:
    parts: list[str] = []
    if manifest_lines > 0:
        parts.extend(["## Manifest (first lines)", *lines[:manifest_lines], ""])

    priority_kw = ("pass_rate", "code05e", "repair", "parallel", "predictions", "syntax", "phase", "track")
    scored = []
    for cid, info in clusters.items():
        text = info["template"] + " " + " ".join(info["samples"])
        priority = any(k in text.lower() for k in priority_kw)
        scored.append((priority, -info["count"], cid, info))
    scored.sort(key=lambda x: (-int(x[0]), x[1]))

    parts.append(f"## Drain Templates (compact, up to {top_n})")
    kept_cids: set[int] = set()
    for _, _, cid, info in scored[:top_n]:
        kept_cids.add(cid)
        tpl = info["template"]
        parts.append(f"- id={cid} count={info['count']} tpl={tpl}")
        if include_samples:
            if include_samples_priority_only and not any(k in tpl.lower() for k in priority_kw):
                continue
            for sample in info["samples"][:1]:
                parts.append(f"  sample: {sample}")

    # Long-tail clusters (rare templates) are often the anomalies.
    if tail_n and tail_n > 0:
        rare = sorted(
            ((info["count"], cid, info) for cid, info in clusters.items() if cid not in kept_cids),
            key=lambda x: (x[0], x[1]),
        )
        parts.append("")
        parts.append(f"## Drain Long Tail (rarest, up to {tail_n})")
        for cnt, cid, info in rare[:tail_n]:
            tpl = info["template"]
            parts.append(f"- id={cid} count={cnt} tpl={tpl}")
            # Always include at least one raw sample for rare clusters so key variables survive (IPs, ports, etc.).
            for sample in info["samples"][:1]:
                parts.append(f"  sample: {sample}")

    if include_error_lines:
        errors = extract_error_lines(lines)
        if errors:
            parts.append("")
            parts.append("## Error / Metric Lines (verbatim)")
            parts.extend(errors)

    return "\n".join(parts)


def _build_standard_payload(
    preprocessed: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> str:
    payload_mode = exp_cfg.get("payload_mode", "drain_compact")
    include_drain = bool(exp_cfg.get("include_drain", True))

    if payload_mode == "indexed_ref":
        payload, idx_stats = build_indexed_payload(
            preprocessed,
            normalize_signatures=bool(exp_cfg.get("warn_err_normalize", True)),
        )
        session.record_phase("line_index", asdict(idx_stats))
        return payload

    if payload_mode == "warn_err":
        compact = _extract_warn_err_cfg(exp_cfg, preprocessed, session)
        return "\n".join(compact)

    if payload_mode == "drain_compact":
        _, clusters = mine_drain(preprocessed, exp_cfg)
        save_drain_artifacts(session, clusters)
        return _compact_drain_payload(
            preprocessed,
            clusters,
            top_n=int(exp_cfg.get("drain_top_n", 30)),
            tail_n=int(exp_cfg.get("drain_tail_n", 0)),
            include_samples=bool(exp_cfg.get("drain_include_samples", False)),
            include_samples_priority_only=bool(exp_cfg.get("drain_include_samples_priority_only", False)),
            include_error_lines=bool(exp_cfg.get("drain_include_error_lines", True)),
            manifest_lines=0,
        )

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
                include_samples_priority_only=bool(exp_cfg.get("drain_include_samples_priority_only", False)),
                include_error_lines=False,
                manifest_lines=0,
            )
            parts.extend(["", drain])
        return "\n".join(parts)

    raise ValueError(f"Unknown payload_mode={payload_mode}")


def _apply_payload_postprocess(
    payload: str,
    *,
    filtered: list[str],
    exp_cfg: dict,
    session: ExperimentSession,
) -> str:
    if exp_cfg.get("word_vocab"):
        payload, wvs = encode_word_vocab(payload, top_n=int(exp_cfg.get("word_vocab_top_n", 15)))
        session.record_phase("word_vocab", asdict(wvs))

    if exp_cfg.get("strip_punctuation"):
        payload, ss = strip_punctuation_payload(payload)
        session.record_phase("strip_punctuation", asdict(ss))

    if exp_cfg.get("use_headroom"):
        from log_guard.preprocess.headroom_compress import compress_text

        payload, hs = compress_text(
            payload,
            profile=str(exp_cfg.get("headroom_profile", "agent-90")),
            target_ratio=float(exp_cfg.get("headroom_target_ratio", 0.3)),
            mode=str(exp_cfg.get("headroom_mode", "log")),
        )
        session.record_phase("headroom", asdict(hs))

    if exp_cfg.get("facts_first"):
        facts = extract_facts(filtered)
        session.record_phase(
            "facts_extract",
            {
                "n_metrics": len(facts.metrics),
                "n_experiments": len(facts.experiments),
            },
        )
        payload = facts.yaml_text + "\n\n---\n\n" + payload

    return payload


def run_compression_v06(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)

    filtered, fs = filter_log_lines(lines)
    session.record_phase("filter", asdict(fs))

    preprocessed = _apply_preprocess_funnel(filtered, exp_cfg, session)
    manifest_lines = int(exp_cfg.get("manifest_lines", 0))

    if exp_cfg.get("headroom_first"):
        from log_guard.preprocess.headroom_compress import compress_lines

        compressed, hs = compress_lines(
            preprocessed,
            profile=str(exp_cfg.get("headroom_profile", "agent-90")),
            target_ratio=float(exp_cfg.get("headroom_target_ratio", 0.3)),
            mode=str(exp_cfg.get("headroom_mode", "log")),
        )
        session.record_phase("headroom_first", asdict(hs))
        parts: list[str] = []
        if exp_cfg.get("facts_first"):
            facts = extract_facts(filtered)
            session.record_phase(
                "facts_extract",
                {"n_metrics": len(facts.metrics), "n_experiments": len(facts.experiments)},
            )
            parts.append(facts.yaml_text)
        parts.append(compressed)
        if exp_cfg.get("layer_warn_err"):
            compact = _extract_warn_err_cfg(exp_cfg, preprocessed, session)
            parts.append("## Layer warn_err\n" + "\n".join(compact))
        payload = "\n\n---\n\n".join(parts)
    else:
        payload = _build_standard_payload(preprocessed, exp_cfg, session)
        payload = _apply_payload_postprocess(payload, filtered=filtered, exp_cfg=exp_cfg, session=session)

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
