"""Run one experiment across multiple eval logs and aggregate judge metrics."""

from __future__ import annotations

import inspect
from statistics import mean
from typing import Any, Callable

from loguru import logger

from analysis._lib.project_config import JUDGE_CRITERIA
from log_guard.eval.dataset_tags import apply_dataset_tags, resolve_dataset_tags
from log_guard.eval.suites import (
    MULTI_EVAL_SUITES,
    eval_paths,
    multi_eval_topic,
)
from log_guard.experiments.common import _build_config, bind_exp_cfg, reset_exp_cfg
from log_guard.session import RESULTS_ROOT, ExperimentSession


def _verdict_from_score(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= 13:
        return "Excellent"
    if score >= 10:
        return "Good"
    if score >= 6:
        return "Needs Improvement"
    return "Poor"


def _avg_int(values: list[int]) -> int | None:
    if not values:
        return None
    return int(round(mean(values)))


def _avg_float(values: list[float]) -> float | None:
    if not values:
        return None
    return round(mean(values), 2)


def aggregate_eval_phases(per_eval: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Average judge + distill phases; keep per-eval detail nested."""
    overall_scores: list[int] = []
    criteria_lists: dict[str, list[int]] = {c: [] for c in JUDGE_CRITERIA}
    criteria_by_eval: dict[str, dict[str, int | None]] = {eid: {} for eid in per_eval}
    per_eval_judge: dict[str, Any] = {}

    distill_in: list[int] = []
    distill_out: list[int] = []
    distill_chars: list[int] = []
    distill_ms: list[float] = []
    per_eval_distill: dict[str, Any] = {}

    filter_in: list[int] = []
    filter_out: list[int] = []

    for eid, bundle in per_eval.items():
        phases = bundle.get("phases", {})
        judge = phases.get("judge", {}) if isinstance(phases.get("judge"), dict) else {}
        per_eval_judge[eid] = judge
        if judge.get("skipped"):
            continue
        if judge.get("overall_score") is not None:
            overall_scores.append(int(judge["overall_score"]))
        crit = judge.get("criteria", {})
        if isinstance(crit, dict):
            for name in JUDGE_CRITERIA:
                entry = crit.get(name, {})
                sc = entry.get("score") if isinstance(entry, dict) else None
                criteria_by_eval[eid][name] = int(sc) if sc is not None else None
                if sc is not None:
                    criteria_lists[name].append(int(sc))

        distill = phases.get("distill", {}) if isinstance(phases.get("distill"), dict) else {}
        per_eval_distill[eid] = distill
        tok = distill.get("tokens", {}) if isinstance(distill.get("tokens"), dict) else {}
        if tok.get("prompt_tokens") is not None:
            distill_in.append(int(tok["prompt_tokens"]))
        if tok.get("candidates_tokens") is not None:
            distill_out.append(int(tok["candidates_tokens"]))
        if distill.get("output_chars") is not None:
            distill_chars.append(int(distill["output_chars"]))
        if distill.get("elapsed_ms") is not None:
            distill_ms.append(float(distill["elapsed_ms"]))

        filt = phases.get("filter", {}) if isinstance(phases.get("filter"), dict) else {}
        if filt.get("input_lines") is not None:
            filter_in.append(int(filt["input_lines"]))
        if filt.get("output_lines") is not None:
            filter_out.append(int(filt["output_lines"]))

    avg_overall = _avg_float([float(x) for x in overall_scores])
    agg_criteria: dict[str, Any] = {}
    for name in JUDGE_CRITERIA:
        avg_sc = _avg_int(criteria_lists[name])
        agg_criteria[name] = {
            "score": avg_sc,
            "score_avg": _avg_float([float(x) for x in criteria_lists[name]]),
            "scores_by_eval": {eid: criteria_by_eval[eid].get(name) for eid in per_eval},
        }

    sample_judge = next(
        (j for j in per_eval_judge.values() if not j.get("skipped")),
        next(iter(per_eval_judge.values()), {}),
    )
    aggregated_judge: dict[str, Any] = {
        "model": sample_judge.get("model"),
        "thinking_level": sample_judge.get("thinking_level"),
        "overall_score": avg_overall,
        "overall_score_avg": avg_overall,
        "overall_scores_by_eval": {
            eid: per_eval_judge[eid].get("overall_score") for eid in per_eval
        },
        "verdict": _verdict_from_score(avg_overall),
        "criteria": agg_criteria,
        "per_eval": per_eval_judge,
        "elapsed_ms": _avg_float(distill_ms) if distill_ms else None,
        "skipped": not overall_scores and any(j.get("skipped") for j in per_eval_judge.values()),
    }

    prompt_avg = _avg_float([float(x) for x in distill_in])
    candidates_avg = _avg_float([float(x) for x in distill_out])
    chars_avg = _avg_float([float(x) for x in distill_chars])
    sample_distill = next(iter(per_eval_distill.values()), {})
    aggregated_distill: dict[str, Any] = {
        "model": sample_distill.get("model"),
        "backend": sample_distill.get("backend"),
        "output_chars": int(round(chars_avg)) if chars_avg is not None else None,
        "output_chars_avg": chars_avg,
        "output_chars_by_eval": {eid: per_eval_distill[eid].get("output_chars") for eid in per_eval},
        "tokens": {
            "prompt_tokens": int(round(prompt_avg)) if prompt_avg is not None else None,
            "candidates_tokens": int(round(candidates_avg)) if candidates_avg is not None else None,
            "prompt_tokens_avg": prompt_avg,
            "candidates_tokens_avg": candidates_avg,
            "prompt_tokens_by_eval": {
                eid: (per_eval_distill[eid].get("tokens") or {}).get("prompt_tokens")
                for eid in per_eval
            },
            "candidates_tokens_by_eval": {
                eid: (per_eval_distill[eid].get("tokens") or {}).get("candidates_tokens")
                for eid in per_eval
            },
        },
        "per_eval": per_eval_distill,
    }

    aggregated_filter: dict[str, Any] | None = None
    if filter_in:
        aggregated_filter = {
            "input_lines_avg": _avg_float([float(x) for x in filter_in]),
            "output_lines_avg": _avg_float([float(x) for x in filter_out]),
        }

    phases: dict[str, Any] = {"judge": aggregated_judge, "distill": aggregated_distill}
    if aggregated_filter:
        phases["filter"] = aggregated_filter
    return phases


def _invoke_runner(
    exp_id: str,
    runner_fn: Callable[..., ExperimentSession],
    exp_cfg: dict[str, Any],
    *,
    preliminary: bool,
    dry_run: bool,
) -> ExperimentSession:
    params = list(inspect.signature(runner_fn).parameters.keys())
    if params and params[0] == "exp_id":
        return runner_fn(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)
    return runner_fn(exp_cfg, preliminary=preliminary, dry_run=dry_run)


def _rel_to_results(run_dir: Path) -> str:
    try:
        return str(run_dir.relative_to(RESULTS_ROOT))
    except ValueError:
        return str(run_dir)


def run_multi_eval_suite(
    exp_id: str,
    runner_fn: Callable[..., ExperimentSession],
    exp_cfg: dict[str, Any],
    *,
    suite_name: str = "kaggle_ml",
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    suite = MULTI_EVAL_SUITES[suite_name]
    eval_ids: list[str] = list(exp_cfg.get("eval_suite", suite["eval_ids"]))
    require_gold: bool = bool(exp_cfg.get("require_gold", suite["require_gold"]))
    skip_judge_default: bool = bool(exp_cfg.get("skip_judge", suite["skip_judge"]))

    suite_cfg = {
        **exp_cfg,
        "topic": multi_eval_topic(suite_name),
        "multi_eval_suite": suite_name,
        "eval_suite": eval_ids,
        "require_gold": require_gold,
        "skip_judge": skip_judge_default,
    }
    parent = ExperimentSession(exp_id, _build_config(exp_id, suite_cfg, preliminary))

    per_eval: dict[str, dict[str, Any]] = {}

    for eid in eval_ids:
        raw, gold = eval_paths(eid)
        if not raw.is_file():
            logger.warning("Skipping eval {} — missing raw log", eid)
            continue
        has_gold = gold.is_file()
        if require_gold and not has_gold:
            logger.warning("Skipping eval {} — missing gold", eid)
            continue

        skip_judge = skip_judge_default or not has_gold
        logger.info("=== {} / {} on eval {} ===", suite_name, exp_id, eid)
        eval_dir = parent.intermediate_dir / f"eval_{eid}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        sub_cfg = {
            **exp_cfg,
            "topic": multi_eval_topic(suite_name),
            "eval_id": eid,
            "multi_eval_suite": suite_name,
            "input_raw": str(raw),
            "input_gold": str(gold) if has_gold else "",
            "session_run_dir": str(eval_dir),
            "multi_eval_subrun": True,
            "skip_judge": skip_judge,
        }
        token = bind_exp_cfg(sub_cfg)
        try:
            sub_session = _invoke_runner(
                exp_id,
                runner_fn,
                sub_cfg,
                preliminary=preliminary,
                dry_run=dry_run,
            )
        except Exception as exc:
            logger.exception("Failed {} / {} on eval {}: {}", suite_name, exp_id, eid, exc)
            per_eval[eid] = {
                "eval_id": eid,
                "dataset": f"{suite_name}/{eid}",
                "input_raw": str(raw),
                "input_gold": str(gold) if has_gold else None,
                "error": str(exc),
                "phases": {},
            }
            reset_exp_cfg(token)
            continue
        else:
            reset_exp_cfg(token)

        per_eval[eid] = {
            "eval_id": eid,
            "dataset": f"{suite_name}/{eid}",
            "input_raw": str(raw),
            "input_gold": str(gold) if has_gold else None,
            "run_dir": _rel_to_results(sub_session.run_dir),
            "phases": sub_session.metrics.get("phases", {}),
        }

    parent.metrics["multi_eval_suite"] = suite_name
    parent.metrics["eval_suite"] = eval_ids
    parent.metrics["evals"] = per_eval
    apply_dataset_tags(parent.metrics, {**suite_cfg, "multi_eval_suite": suite_name, "eval_suite": eval_ids})
    parent.metrics["phases"] = aggregate_eval_phases(per_eval)
    parent.flush_metrics()

    judge_phase = parent.metrics["phases"].get("judge", {})
    if judge_phase.get("skipped"):
        logger.info(
            "Multi-eval {}/{} complete: {} logs (judge skipped — no gold)",
            suite_name,
            exp_id,
            len(per_eval),
        )
    else:
        avg = judge_phase.get("overall_score_avg")
        logger.info(
            "Multi-eval {}/{} complete: avg {}/15 over {} logs",
            suite_name,
            exp_id,
            avg,
            len(per_eval),
        )
    return parent
