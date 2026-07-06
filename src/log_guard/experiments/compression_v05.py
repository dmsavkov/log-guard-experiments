"""v0.5: local evidence extraction (phi/llama) + Gemini distill.

Goal: improve faithfulness/error_coverage/completeness by forcing local models
to emit only verbatim evidence lines, then letting Gemini structure them.
"""

from __future__ import annotations

import json

from loguru import logger

from log_guard.eval.judge import run_judge
from log_guard.experiments.common import _build_config, _generate_distill_text, load_lines
from log_guard.genai import DEFAULT_JUDGE_MODEL, generate_text as google_generate_text
from log_guard.log_prep import load_gold
from log_guard.preprocess.pipeline import run_pipeline
from log_guard.session import DATA_GOLD, ExperimentSession
from prompts import distiller_system, ollama_evidence_extractor_system


def _safe_json(text: str) -> dict:
    try:
        obj = json.loads(text)
        # Some local models wrap the object in a one-element list.
        if isinstance(obj, list):
            if obj and isinstance(obj[0], dict):
                return obj[0]
            return {"metrics": [], "events": [], "errors": [], "_raw": text[:2000]}
        if isinstance(obj, dict):
            return obj
        return {"metrics": [], "events": [], "errors": [], "_raw": text[:2000]}
    except Exception:
        return {"metrics": [], "events": [], "errors": [], "_raw": text[:2000]}


def run_local_evidence_then_gemini(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)

    payload, compress_stats = run_pipeline(lines, exp_cfg)
    session.record_phase("compress", compress_stats)
    session.save_intermediate("compressed_payload.txt", payload)

    if dry_run:
        session.record_phase("distill", {"dry_run": True, "payload_chars": len(payload)})
        session.record_phase("judge", {"dry_run": True})
        return session

    max_retries = 3 if preliminary else 25

    # Map: local model extracts verbatim evidence JSON per chunk.
    chunk_chars = int(exp_cfg.get("evidence_chunk_chars", 6000))
    chunks = [payload[i : i + chunk_chars] for i in range(0, len(payload), chunk_chars)]
    logger.info("Evidence map: {} chunks × ~{} chars", len(chunks), chunk_chars)

    map_cfg = {
        **exp_cfg,
        "backend": "ollama",
        "model": exp_cfg["map_model"],
        "temperature": exp_cfg.get("map_temperature", 0.0),
    }

    metrics: list[dict] = []
    events: list[dict] = []
    errors: list[dict] = []
    per_chunk: list[dict] = []

    for idx, chunk in enumerate(chunks):
        text, tokens, ms = _generate_distill_text(
            exp_cfg=map_cfg,
            system=ollama_evidence_extractor_system,
            user=f"Log segment {idx + 1}/{len(chunks)}:\n\n{chunk}",
            max_retries=max_retries,
        )
        obj = _safe_json(text)
        metrics.extend(obj.get("metrics") or [])
        events.extend(obj.get("events") or [])
        errors.extend(obj.get("errors") or [])
        per_chunk.append({"chunk": idx, "elapsed_ms": ms, "tokens": tokens})

    def _dedup(items: list[dict]) -> list[dict]:
        seen: set[str] = set()
        out: list[dict] = []
        for it in items:
            key = json.dumps(it, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            out.append(it)
        return out

    evidence_doc = {
        "metrics": _dedup(metrics),
        "events": _dedup(events),
        "errors": _dedup(errors),
    }
    session.save_intermediate("evidence.json", json.dumps(evidence_doc, indent=2, ensure_ascii=False))
    session.record_phase(
        "map",
        {
            "n_chunks": len(chunks),
            "model": exp_cfg["map_model"],
            "per_chunk": per_chunk,
            "n_metrics": len(evidence_doc["metrics"]),
            "n_events": len(evidence_doc["events"]),
            "n_errors": len(evidence_doc["errors"]),
        },
    )

    # Reduce: Gemini turns evidence into LogGuard surrogate.
    reduce_model = exp_cfg.get("reduce_model", exp_cfg["model"])
    reduce_payload = json.dumps(evidence_doc, indent=2, ensure_ascii=False)
    distillation, reduce_tokens, reduce_ms = google_generate_text(
        model=reduce_model,
        system=distiller_system,
        user=(
            "Distill the following EVIDENCE JSON into a LogGuard surrogate.\n"
            "Facts only. Every metric and event you mention MUST be supported by an evidence string.\n\n"
            f"{reduce_payload}"
        ),
        temperature=exp_cfg.get("temperature", 0.2),
        max_retries=max_retries,
    )
    session.save_distillation(distillation)
    session.record_phase(
        "reduce",
        {"model": reduce_model, "elapsed_ms": reduce_ms, "tokens": reduce_tokens, "input_chars": len(reduce_payload)},
    )

    gold = load_gold(DATA_GOLD)
    run_judge(
        session,
        gold_text=gold,
        distillation_text=distillation,
        model=exp_cfg.get("judge_model", DEFAULT_JUDGE_MODEL),
        max_retries=max_retries,
        thinking_level=exp_cfg.get("judge_thinking_level"),
    )
    return session

