from dataclasses import asdict

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.log_filter import filter_log_lines
from log_guard.session import ExperimentSession
from loguru import logger


def run_baseline_filtered(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "baseline_filtered"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)
    filtered, stats = filter_log_lines(lines)
    session.record_phase("filter", asdict(stats))
    session.save_intermediate("filtered_log.txt", "\n".join(filtered))
    payload = "\n".join(filtered)
    logger.info("baseline_filtered: {} → {} lines", stats.input_lines, stats.output_lines)
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session
