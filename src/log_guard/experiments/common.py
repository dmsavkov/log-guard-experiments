from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path

from log_guard.eval.dataset_tags import apply_dataset_tags
from log_guard.eval.judge import run_judge
from log_guard.genai import DEFAULT_JUDGE_MODEL, generate_text as google_generate_text
from log_guard.log_prep import file_sha256, load_gold
from log_guard import ollama_client
from log_guard.session import DATA_GOLD, DATA_RAW, ExperimentSession
from log_guard.prompts_distill import distiller_system

_exp_cfg_ctx: ContextVar[dict | None] = ContextVar("log_guard_exp_cfg", default=None)


def bind_exp_cfg(exp_cfg: dict) -> object:
    return _exp_cfg_ctx.set(exp_cfg)


def reset_exp_cfg(token: object) -> None:
    _exp_cfg_ctx.reset(token)  # type: ignore[arg-type]


def _active_exp_cfg(exp_cfg: dict | None) -> dict:
    if exp_cfg is not None:
        return exp_cfg
    return _exp_cfg_ctx.get() or {}


def resolve_eval_paths(exp_cfg: dict | None = None) -> tuple[Path, Path]:
    cfg = _active_exp_cfg(exp_cfg)
    if cfg.get("input_raw") and cfg.get("input_gold"):
        return Path(cfg["input_raw"]), Path(cfg["input_gold"])
    eval_id = cfg.get("eval_id")
    if eval_id:
        root = DATA_RAW.parent.parent
        return root / "raw" / f"{eval_id}.txt", root / "gold" / f"{eval_id}.txt"
    return DATA_RAW, DATA_GOLD


def _build_config(exp_id: str, exp_cfg: dict, preliminary: bool) -> dict:
    raw_path, gold_path = resolve_eval_paths(exp_cfg)
    return {
        "exp_id": exp_id,
        "preliminary": preliminary,
        "seed": exp_cfg.get("seed", 42),
        "topic": exp_cfg.get("topic", "v0.2"),
        "judge_model": exp_cfg.get("judge_model", DEFAULT_JUDGE_MODEL),
        **exp_cfg,
        "input_raw": str(raw_path),
        "input_gold": str(gold_path),
        "input_sha256": file_sha256(raw_path),
    }


def _generate_distill_text(
    *,
    exp_cfg: dict,
    system: str,
    user: str,
    max_retries: int,
) -> tuple[str, dict, float]:
    backend = exp_cfg.get("backend", "google")
    model = exp_cfg["model"]
    temperature = exp_cfg.get("temperature", 0.2)

    if backend == "ollama":
        # Ollama has no retry wrapper; single attempt per call site.
        return ollama_client.generate_text(
            model=model,
            system=system,
            user=user,
            temperature=temperature,
            host=exp_cfg.get("ollama_host"),
            timeout=exp_cfg.get("ollama_timeout", 600.0),
            num_ctx=exp_cfg.get("ollama_num_ctx"),
        )
    return google_generate_text(
        model=model,
        system=system,
        user=user,
        temperature=temperature,
        max_retries=max_retries,
    )


def _distill_and_judge(
    session: ExperimentSession,
    *,
    exp_cfg: dict,
    user_payload: str,
    system: str | None = None,
    user_prefix: str = "Distill the following log content:",
    preliminary: bool,
    dry_run: bool,
    post_distill_fn: Callable[[str], str] | None = None,
) -> None:
    model = exp_cfg["model"]
    max_retries = 3 if preliminary else 25
    distill_system = system or distiller_system

    if dry_run:
        from loguru import logger

        judge_note = "skipped" if exp_cfg.get("skip_judge") else exp_cfg.get("judge_model", DEFAULT_JUDGE_MODEL)
        logger.info(
            "DRY RUN — would distill {} chars with {} ({}), judge: {}",
            len(user_payload),
            model,
            exp_cfg.get("backend", "google"),
            judge_note,
        )
        session.record_phase("distill", {"dry_run": True, "input_chars": len(user_payload)})
        session.record_phase("judge", {"dry_run": True, "skipped": bool(exp_cfg.get("skip_judge"))})
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    distillation, distill_tokens, distill_ms = _generate_distill_text(
        exp_cfg=exp_cfg,
        system=distill_system,
        user=f"{user_prefix}\n\n{user_payload}",
        max_retries=max_retries,
    )
    if post_distill_fn is not None:
        distillation = post_distill_fn(distillation)
    session.save_distillation(distillation)
    session.record_phase(
        "distill",
        {
            "model": model,
            "backend": exp_cfg.get("backend", "google"),
            "elapsed_ms": distill_ms,
            "tokens": distill_tokens,
            "output_chars": len(distillation),
        },
    )

    if exp_cfg.get("skip_judge"):
        session.record_phase(
            "judge",
            {"skipped": True, "reason": exp_cfg.get("skip_judge_reason", "no_gold")},
        )
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    # session.config carries eval_id-resolved paths from _build_config; exp_cfg alone
    # may only have eval_id (probe batches) and would otherwise default to 10.txt gold.
    _, gold_path = resolve_eval_paths(session.config)
    gold = load_gold(gold_path)
    run_judge(
        session,
        gold_text=gold,
        distillation_text=distillation,
        model=exp_cfg.get("judge_model"),
        max_retries=max_retries,
        thinking_level=exp_cfg.get("judge_thinking_level"),
    )
    apply_dataset_tags(session.metrics, session.config)
    session.flush_metrics()


def _run_judge_only(
    session: ExperimentSession,
    *,
    exp_cfg: dict,
    distillation_text: str,
    preliminary: bool,
    dry_run: bool,
    skip_reason: str = "passthrough",
) -> None:
    """Run judge on assembled output when LLM distill was skipped."""
    if dry_run:
        session.record_phase("judge", {"dry_run": True, "distill_skipped": skip_reason})
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    if exp_cfg.get("skip_judge"):
        session.record_phase(
            "judge",
            {"skipped": True, "reason": exp_cfg.get("skip_judge_reason", "no_gold")},
        )
        apply_dataset_tags(session.metrics, session.config)
        session.flush_metrics()
        return

    _, gold_path = resolve_eval_paths(session.config)
    gold = load_gold(gold_path)
    max_retries = 3 if preliminary else 25
    run_judge(
        session,
        gold_text=gold,
        distillation_text=distillation_text,
        model=exp_cfg.get("judge_model"),
        max_retries=max_retries,
        thinking_level=exp_cfg.get("judge_thinking_level"),
    )
    apply_dataset_tags(session.metrics, session.config)
    session.flush_metrics()


def load_lines(preliminary: bool, exp_cfg: dict | None = None) -> tuple[list[str], list[str]]:
    """Return (cleaned_lines, raw_lines_after_header_strip)."""
    from log_guard.log_prep import clean_log_content, strip_kaggle_header

    raw_path, _ = resolve_eval_paths(exp_cfg)
    raw = raw_path.read_text(encoding="utf-8", errors="ignore")
    raw = strip_kaggle_header(raw)
    raw_lines = [ln for ln in raw.splitlines() if ln.strip()]
    cleaned = clean_log_content(raw)
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if preliminary:
        lines = lines[:150]
        raw_lines = raw_lines[:500]
    return lines, raw_lines
