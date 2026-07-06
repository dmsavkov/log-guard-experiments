"""Shared Ollama map → reduce distillation pipeline."""

from dataclasses import asdict

from loguru import logger

from log_guard.chunking import word_chunks
from log_guard.eval.judge import run_judge
from log_guard.experiments.common import _build_config, _generate_distill_text, load_lines
from log_guard.genai import generate_text as google_generate_text
from log_guard.log_filter import filter_log_lines
from log_guard.log_prep import load_gold
from log_guard.session import DATA_GOLD, ExperimentSession
from prompts import chunk_summarizer_system, distiller_system, logwhisperer_follow_merge, logwhisperer_summarize


def run_ollama_mapreduce(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    """Map: Ollama per-chunk summaries. Reduce: Gemini or Ollama final distillation."""
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)
    if exp_cfg.get("use_log_filter"):
        lines, stats = filter_log_lines(lines)
        session.record_phase("filter", asdict(stats))
    full_text = "\n".join(lines)
    chunks = word_chunks(full_text, exp_cfg["words_per_chunk"])
    logger.info(
        "Map-reduce {}: {} chunks × ~{} words, map={}, reduce={}",
        exp_id,
        len(chunks),
        exp_cfg["words_per_chunk"],
        exp_cfg["map_model"],
        exp_cfg.get("reduce_model", exp_cfg["map_model"]),
    )

    max_retries = 3 if preliminary else 25
    map_system = exp_cfg.get("map_system_prompt", chunk_summarizer_system)
    reduce_system = exp_cfg.get("reduce_system_prompt", distiller_system)
    reduce_user_prefix = exp_cfg.get(
        "reduce_user_prefix",
        "Distill these segment summaries into one LogGuard surrogate:",
    )

    if dry_run:
        session.record_phase("map", {"dry_run": True, "n_chunks": len(chunks)})
        session.record_phase("reduce", {"dry_run": True})
        session.record_phase("judge", {"dry_run": True})
        return session

    map_cfg = {
        **exp_cfg,
        "model": exp_cfg["map_model"],
        "backend": "ollama",
    }
    chunk_summaries: list[str] = []
    map_tokens_total = {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0}
    per_chunk: list[dict] = []

    for idx, chunk in enumerate(chunks):
        summary, tokens, ms = _generate_distill_text(
            exp_cfg=map_cfg,
            system=map_system,
            user=f"Log segment {idx + 1}/{len(chunks)}:\n\n{chunk}",
            max_retries=max_retries,
        )
        chunk_summaries.append(f"### Segment {idx + 1}\n{summary}")
        per_chunk.append({"chunk": idx, "elapsed_ms": ms, "tokens": tokens})
        for k in map_tokens_total:
            if tokens.get(k) is not None:
                map_tokens_total[k] = (map_tokens_total[k] or 0) + tokens[k]

    session.save_intermediate("chunk_summaries.md", "\n\n".join(chunk_summaries))
    session.record_phase("map", {"n_chunks": len(chunks), "tokens": map_tokens_total, "per_chunk": per_chunk})

    reduce_payload = "\n\n".join(chunk_summaries)
    reduce_backend = exp_cfg.get("reduce_backend", "google")
    reduce_model = exp_cfg["reduce_model"]
    reduce_user = f"{reduce_user_prefix}\n\n{reduce_payload}"

    if reduce_backend == "ollama":
        reduce_cfg = {**exp_cfg, "model": reduce_model, "backend": "ollama"}
        distillation, reduce_tokens, reduce_ms = _generate_distill_text(
            exp_cfg=reduce_cfg,
            system=reduce_system,
            user=reduce_user,
            max_retries=max_retries,
        )
    else:
        distillation, reduce_tokens, reduce_ms = google_generate_text(
            model=reduce_model,
            system=reduce_system,
            user=reduce_user,
            temperature=exp_cfg.get("temperature", 0.2),
            max_retries=max_retries,
        )

    session.save_distillation(distillation)
    session.record_phase(
        "reduce",
        {
            "model": reduce_model,
            "backend": reduce_backend,
            "elapsed_ms": reduce_ms,
            "tokens": reduce_tokens,
            "input_chars": len(reduce_payload),
        },
    )

    gold = load_gold(DATA_GOLD)
    run_judge(
        session,
        gold_text=gold,
        distillation_text=distillation,
        model=exp_cfg.get("judge_model"),
        max_retries=max_retries,
        thinking_level=exp_cfg.get("judge_thinking_level"),
    )
    return session


def run_llama_mapreduce_gemini(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return run_ollama_mapreduce("llama_mapreduce_gemini", exp_cfg, **kwargs)


def run_llama_mapreduce_gemini_v2(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return run_ollama_mapreduce("llama_mapreduce_gemini_v2", exp_cfg, **kwargs)


def run_baseline_ollama_phi_chunked(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return run_ollama_mapreduce("baseline_ollama_phi_chunked", exp_cfg, **kwargs)


def run_logwhisperer_phi_mapreduce(exp_cfg: dict, **kwargs) -> ExperimentSession:
    # LogWhisperer follow workflow: chunk summarize with LW prompt, merge with LW merge prompt.
    cfg = {
        **exp_cfg,
        "map_system_prompt": logwhisperer_summarize,
        "reduce_system_prompt": logwhisperer_follow_merge,
        "reduce_user_prefix": "Merge these segment summaries into one log analysis report:",
    }
    return run_ollama_mapreduce("logwhisperer_phi_mapreduce", cfg, **kwargs)
