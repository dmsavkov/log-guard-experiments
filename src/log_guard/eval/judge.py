from log_guard.eval.schemas import JudgeReport
from log_guard.genai import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_THINKING_LEVEL,
    generate_json,
)
from log_guard.session import ExperimentSession
from log_guard.prompts_distill import log_evaluator


def run_judge(
    session: ExperimentSession,
    *,
    gold_text: str,
    distillation_text: str,
    model: str | None = None,
    max_retries: int,
    thinking_level: str | None = DEFAULT_JUDGE_THINKING_LEVEL,
) -> JudgeReport:
    judge_model = model or DEFAULT_JUDGE_MODEL
    user = (
        f"**Golden Reference:**\n{gold_text}\n\n"
        f"**Distilled Output:**\n{distillation_text}"
    )
    raw_path = str(session.intermediate_dir / "judge_raw.txt")
    report, tokens, elapsed_ms = generate_json(
        model=judge_model,
        system=log_evaluator,
        user=user,
        schema=JudgeReport,
        temperature=0.0,
        max_retries=max_retries,
        raw_save_path=raw_path,
        thinking_level=thinking_level,
    )
    session.record_phase(
        "judge",
        {
            "model": judge_model,
            "thinking_level": thinking_level,
            "elapsed_ms": elapsed_ms,
            "tokens": tokens,
            "overall_score": report.overall_score,
            "verdict": report.verdict,
            "verdict_summary": report.verdict_summary,
            "criteria": {
                "time_to_read": report.time_to_read.model_dump(),
                "concision": report.concision.model_dump(),
                "faithfulness": report.faithfulness.model_dump(),
                "error_coverage": report.error_coverage.model_dump(),
                "completeness": report.completeness.model_dump(),
            },
        },
    )
    return report
