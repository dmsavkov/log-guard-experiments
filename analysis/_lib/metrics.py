"""Normalize LogGuard metrics.json phases into leaderboard rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis._lib.project_config import JUDGE_CRITERIA, LOG_GUARD_CONFIG, SCORE_HIGHLIGHT_THRESHOLD


def _ms_to_sec(ms: Any) -> float | None:
    if ms is None:
        return None
    try:
        return round(float(ms) / 1000.0, 2)
    except (TypeError, ValueError):
        return None


def _token_field(phase: dict[str, Any] | None, field: str) -> int | None:
    if not phase:
        return None
    tokens = phase.get("tokens")
    if not isinstance(tokens, dict):
        return None
    val = tokens.get(field)
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _executor_tokens(phase: dict[str, Any] | None) -> tuple[int | None, int | None, int | None, str | None]:
    """Return (input, output, total, source) for the distill/reduce executor phase."""
    if not phase:
        return None, None, None, None
    tokens = phase.get("tokens")
    if not isinstance(tokens, dict):
        return None, None, None, None

    inp = _token_field(phase, "prompt_tokens")
    out = _token_field(phase, "candidates_tokens")
    total = _token_field(phase, "total_tokens")
    source = "api" if inp is not None or out is not None else None

    if inp is None and tokens.get("estimated_input_words") is not None:
        inp = int(tokens["estimated_input_words"])
        source = "estimated_words"
    if out is None and tokens.get("estimated_output_words") is not None:
        out = int(tokens["estimated_output_words"])
        source = "estimated_words"
    if total is None and inp is not None and out is not None:
        total = inp + out
    return inp, out, total, source


def _sum_phase_elapsed_ms(phases: dict[str, Any], *names: str) -> float | None:
    total = 0.0
    found = False
    for name in names:
        phase = phases.get(name)
        if not isinstance(phase, dict):
            continue
        if "elapsed_ms" in phase and phase["elapsed_ms"] is not None:
            total += float(phase["elapsed_ms"])
            found = True
        if name == "map" and isinstance(phase.get("per_chunk"), list):
            for chunk in phase["per_chunk"]:
                if isinstance(chunk, dict) and chunk.get("elapsed_ms") is not None:
                    total += float(chunk["elapsed_ms"])
                    found = True
    return total if found else None


def _sum_total_tokens(phases: dict[str, Any]) -> int | None:
    total = 0
    found = False
    for name, phase in phases.items():
        if not isinstance(phase, dict) or name == "map":
            continue
        tok = _token_field(phase, "total_tokens")
        if tok is not None:
            total += tok
            found = True
    return total if found else None


def _distill_phase(phases: dict[str, Any]) -> dict[str, Any] | None:
    for name in LOG_GUARD_CONFIG.distill_phase_names:
        phase = phases.get(name)
        if isinstance(phase, dict):
            return phase
    return None


def _criteria_scores(judge: dict[str, Any]) -> dict[str, int | None]:
    criteria = judge.get("criteria")
    if not isinstance(criteria, dict):
        return {f"judge_{c}": None for c in JUDGE_CRITERIA}
    out: dict[str, int | None] = {}
    for name in JUDGE_CRITERIA:
        entry = criteria.get(name)
        score = entry.get("score") if isinstance(entry, dict) else None
        out[f"judge_{name}"] = int(score) if score is not None else None
    return out


def log_input_chars(run_dir: Path, phases: dict[str, Any]) -> int | None:
    """Character length of log text fed to the executor (filtered log or reduce input)."""
    filtered = run_dir / "intermediate" / "filtered_log.txt"
    if filtered.is_file():
        return len(filtered.read_text(encoding="utf-8"))
    reduce_p = phases.get("reduce")
    if isinstance(reduce_p, dict) and reduce_p.get("input_chars") is not None:
        return int(reduce_p["input_chars"])
    return None


def leaderboard_row(
    *,
    topic: str,
    experiment: str,
    run_timestamp: str,
    run_dir: str,
    run_dir_path: Path | None,
    config: dict[str, Any],
    metrics: dict[str, Any],
    last_updated: str | None = None,
) -> dict[str, Any]:
    """One CSV row from a finished run's metrics.json + config.json."""
    phases = metrics.get("phases")
    if not isinstance(phases, dict):
        phases = {}

    filter_p = phases.get("filter") if isinstance(phases.get("filter"), dict) else {}
    judge_p = phases.get("judge") if isinstance(phases.get("judge"), dict) else {}
    distill_p = _distill_phase(phases)
    map_p = phases.get("map") if isinstance(phases.get("map"), dict) else {}
    drain_p = phases.get("drain") if isinstance(phases.get("drain"), dict) else {}
    anomaly_p = phases.get("anomaly") if isinstance(phases.get("anomaly"), dict) else {}

    log_in = filter_p.get("input_lines")
    log_out = filter_p.get("output_lines")
    compression = None
    if isinstance(log_in, (int, float)) and log_in and isinstance(log_out, (int, float)):
        compression = round(float(log_out) / float(log_in), 4)

    overall = judge_p.get("overall_score")
    if overall is not None and isinstance(overall, float):
        overall = round(overall, 2)
    criteria = _criteria_scores(judge_p)
    pipeline_ms = _sum_phase_elapsed_ms(phases, *LOG_GUARD_CONFIG.pipeline_phases)
    exec_in, exec_out, exec_total, exec_source = _executor_tokens(distill_p)
    map_elapsed_ms = _sum_phase_elapsed_ms(phases, "map")
    executor_elapsed_ms = (distill_p or {}).get("elapsed_ms")
    if map_elapsed_ms and executor_elapsed_ms:
        executor_elapsed_ms = float(map_elapsed_ms) + float(executor_elapsed_ms)
    elif map_elapsed_ms:
        executor_elapsed_ms = map_elapsed_ms

    input_chars = log_input_chars(run_dir_path, phases) if run_dir_path else None

    row: dict[str, Any] = {
        "topic": topic,
        "experiment": experiment,
        "run_timestamp": run_timestamp,
        "preliminary": config.get("preliminary"),
        "judge_overall_score": overall,
        "judge_verdict": judge_p.get("verdict"),
        "score_above_threshold": (
            bool(overall is not None and int(overall) > SCORE_HIGHLIGHT_THRESHOLD)
            if overall is not None
            else None
        ),
        **criteria,
        "executor_input_tokens": exec_in,
        "executor_output_tokens": exec_out,
        "executor_tokens_source": exec_source,
        "pipeline_elapsed_sec": _ms_to_sec(pipeline_ms),
        "log_input_chars": input_chars,
        "distilled_chars": (distill_p or {}).get("output_chars"),
        "executor_model": (distill_p or {}).get("model") or config.get("model"),
        "executor_backend": (distill_p or {}).get("backend") or config.get("backend"),
        "run_dir": run_dir,
        "last_updated": last_updated,
        "executor_elapsed_sec": _ms_to_sec(executor_elapsed_ms),
        "executor_total_tokens": exec_total,
        "judge_model": judge_p.get("model") or config.get("judge_model"),
        "judge_thinking_level": judge_p.get("thinking_level") or config.get("judge_thinking_level"),
        "judge_elapsed_sec": _ms_to_sec(judge_p.get("elapsed_ms")),
        "judge_prompt_tokens": _token_field(judge_p, "prompt_tokens"),
        "judge_candidates_tokens": _token_field(judge_p, "candidates_tokens"),
        "judge_total_tokens": _token_field(judge_p, "total_tokens"),
        "map_n_chunks": map_p.get("n_chunks"),
        "map_elapsed_sec": _ms_to_sec(map_elapsed_ms),
        "reduce_model": phases.get("reduce", {}).get("model") if isinstance(phases.get("reduce"), dict) else None,
        "reduce_elapsed_sec": _ms_to_sec(
            phases.get("reduce", {}).get("elapsed_ms") if isinstance(phases.get("reduce"), dict) else None
        ),
        "reduce_total_tokens": _token_field(
            phases.get("reduce") if isinstance(phases.get("reduce"), dict) else None, "total_tokens"
        ),
        "filter_compression_ratio": compression,
        "filter_dropped_progress": filter_p.get("dropped_progress"),
        "filter_priority_kept": filter_p.get("priority_kept"),
        "drain_n_clusters": drain_p.get("n_clusters"),
        "anomaly_n_windows": anomaly_p.get("n_windows") or anomaly_p.get("n_anomalous_windows"),
        "pipeline_total_tokens": _sum_total_tokens(phases),
        "config_temperature": config.get("temperature"),
        "config_seed": config.get("seed"),
    }

    eval_suite = metrics.get("eval_suite")
    multi_suite = metrics.get("multi_eval_suite") or config.get("multi_eval_suite")
    eval_id = metrics.get("eval_id") or config.get("eval_id")
    dataset = metrics.get("dataset")
    if eval_id:
        row["eval_id"] = str(eval_id)
    if dataset:
        row["dataset"] = dataset
    elif eval_id and topic:
        row["dataset"] = f"{topic}/{eval_id}"
    if multi_suite:
        row["multi_eval_suite"] = multi_suite
    if isinstance(eval_suite, list):
        row["eval_suite"] = ",".join(str(x) for x in eval_suite)
        by_eval = judge_p.get("overall_scores_by_eval")
        if isinstance(by_eval, dict):
            for eid in eval_suite:
                row[f"judge_score_eval_{eid}"] = by_eval.get(str(eid))

    return row


def judge_feedback_by_criterion(judge: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract score + feedback per criterion for LLM reports."""
    criteria = judge.get("criteria")
    if not isinstance(criteria, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name in JUDGE_CRITERIA:
        entry = criteria.get(name)
        if isinstance(entry, dict):
            out[name] = {"score": entry.get("score"), "feedback": entry.get("feedback", "")}
    return out
