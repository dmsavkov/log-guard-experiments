"""v0.4 deterministic compression + Gemini distillation experiments."""

from __future__ import annotations

from loguru import logger

from log_guard.eval.judge import run_judge
from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.genai import DEFAULT_JUDGE_MODEL, generate_text as google_generate_text
from log_guard.log_prep import load_gold
from log_guard.preprocess.pipeline import run_pipeline
from log_guard.preprocess.vocab import (
    entropy_stripped,
    err_compact,
    json_ref,
    metric_line,
    path_ref,
    rle_block,
    tensor_meta,
    trace_graph,
    warn_compact,
)
from log_guard.session import DATA_GOLD, ExperimentSession
from prompts import (
    distiller_compact,
    distiller_fewshot,
    distiller_polish_only,
    distiller_structured,
    distiller_system,
    distiller_ultra_compact,
    distiller_yaml,
)

_PROMPTS = {
    "default": distiller_system,
    "compact": distiller_compact,
    "ultra": distiller_ultra_compact,
    "structured": distiller_structured,
    "polish": distiller_polish_only,
    "fewshot": distiller_fewshot,
    "yaml": distiller_yaml,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def _rle_mapreduce_reduce(
    session: ExperimentSession,
    *,
    exp_cfg: dict,
    payload: str,
    preliminary: bool,
) -> str:
    """Split RLE payload into line chunks; Gemini reduce (deterministic map)."""
    max_retries = 3 if preliminary else 25
    lines = [ln for ln in payload.splitlines() if ln.strip()]
    chunk_size = exp_cfg.get("rle_chunk_lines", 25)
    segments: list[str] = []
    for i in range(0, len(lines), chunk_size):
        segments.append("\n".join(lines[i : i + chunk_size]))

    logger.info("RLE map-reduce: {} segments × ~{} lines", len(segments), chunk_size)
    session.save_intermediate("rle_segments.txt", "\n\n---\n\n".join(segments))
    session.record_phase("map", {"n_segments": len(segments), "backend": "deterministic"})

    reduce_model = exp_cfg.get("reduce_model", exp_cfg["model"])
    merged_parts: list[str] = []
    for idx, seg in enumerate(segments):
        summary, tokens, ms = google_generate_text(
            model=reduce_model,
            system=distiller_compact,
            user=f"Compress segment {idx + 1}/{len(segments)} to 5 bullets. Preserve pass_rate values:\n\n{seg}",
            temperature=exp_cfg.get("temperature", 0.2),
            max_retries=max_retries,
        )
        merged_parts.append(f"### Segment {idx + 1}\n{summary}")
        session.record_phase(f"map_seg_{idx}", {"elapsed_ms": ms, "tokens": tokens})

    reduce_payload = "\n\n".join(merged_parts)
    distillation, reduce_tokens, reduce_ms = google_generate_text(
        model=reduce_model,
        system=distiller_system,
        user=f"Distill these segment summaries into one LogGuard surrogate:\n\n{reduce_payload}",
        temperature=exp_cfg.get("temperature", 0.2),
        max_retries=max_retries,
    )
    session.record_phase(
        "reduce",
        {"model": reduce_model, "elapsed_ms": reduce_ms, "tokens": reduce_tokens},
    )
    return distillation


def _token_vocab_profile(session: ExperimentSession, payload: str) -> None:
    """Measurement-only: compare tag string densities (no judge)."""
    samples = {
        "rle_block": rle_block(cluster_id=42, count=5000, template="Epoch <*> Loss <*>", first="2.45", last="0.12"),
        "metric_line": metric_line("pass_rate", "0.310", experiment="code_eval"),
        "trace_graph": trace_graph("main() -> train() -> CUDAOutOfMemoryError"),
        "tensor_meta": tensor_meta("(64,3)", "float32"),
        "bracket_tensor": "[Tensor: shape=(64,3), dtype=float32]",
        "warn_compact": warn_compact("TRANSFORMERS_CACHE deprecated"),
        "err_compact": err_compact("CUDA OOM"),
        "path_ref": path_ref("[SITE-PACKAGES]/torch/nn/functional.py:234"),
        "entropy_stripped": entropy_stripped(45.0),
        "json_ref": json_ref("a3f9c2", 12.0, "status,results"),
    }
    profile = {name: {"chars": len(s), "words": len(s.split())} for name, s in samples.items()}
    profile["payload_chars"] = len(payload)
    profile["payload_words"] = len(payload.split())
    session.record_phase("token_vocab_profile", profile)
    session.save_intermediate("vocab_profile.json", str(profile))


def run_compression_v04(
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

    mode = exp_cfg.get("mode", "distill")
    max_retries = 3 if preliminary else 25

    if dry_run:
        session.record_phase("distill", {"dry_run": True, "payload_chars": len(payload)})
        session.record_phase("judge", {"dry_run": True})
        return session

    if mode == "token_profile":
        _token_vocab_profile(session, payload)
        session.record_phase("judge", {"skipped": True, "reason": "measurement_only"})
        return session

    if mode == "rle_mapreduce":
        distillation = _rle_mapreduce_reduce(session, exp_cfg=exp_cfg, payload=payload, preliminary=preliminary)
        session.save_distillation(distillation)
        session.record_phase("distill", {"mode": "rle_mapreduce", "output_chars": len(distillation)})
    else:
        system = _resolve_prompt(exp_cfg)
        _distill_and_judge(
            session,
            exp_cfg=exp_cfg,
            user_payload=payload,
            system=system,
            preliminary=preliminary,
            dry_run=False,
        )
        return session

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
