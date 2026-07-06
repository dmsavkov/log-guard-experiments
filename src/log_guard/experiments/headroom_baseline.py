"""Headroom LogCompressor as external preprocess → baseline Gemini distill."""

from dataclasses import asdict

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.headroom_compress import compress_log
from log_guard.session import ExperimentSession
from loguru import logger


def run_headroom_log_baseline_gemini(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "headroom_log_baseline_gemini"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    _, lines = load_lines(preliminary)
    raw = "\n".join(lines)
    compressed, hs = compress_log(raw)
    session.save_intermediate("headroom_input.txt", raw)
    session.save_intermediate("headroom_compressed.txt", compressed)
    session.record_phase("headroom_log", asdict(hs))
    logger.info(
        "headroom_log_baseline_gemini: {} lines, {} -> {} chars (ratio {})",
        len(lines),
        hs.input_chars,
        hs.output_chars,
        hs.compression_ratio,
    )
    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=compressed,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
