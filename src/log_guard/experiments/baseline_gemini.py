from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.session import DATA_RAW, ExperimentSession
from loguru import logger


def run_baseline_gemini(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "baseline_gemini"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary, exp_cfg)
    payload = "\n".join(lines)
    logger.info("Baseline: {} cleaned lines, {} chars", len(lines), len(payload))
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session
