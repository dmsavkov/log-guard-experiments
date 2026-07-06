from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.preprocess.anomaly import (
    bucket_lines_by_window,
    build_anomaly_payload,
    detect_window_anomalies,
)
from log_guard.session import ExperimentSession


def run_simpler_anomaly(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "simpler_anomaly"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    _, raw_lines = load_lines(preliminary)

    window_sec = exp_cfg["window_minutes"] * 60
    buckets = bucket_lines_by_window(raw_lines, window_sec)
    df, buckets, metrics = detect_window_anomalies(
        buckets,
        window_minutes=exp_cfg["window_minutes"],
        tfidf_max_features=exp_cfg["tfidf_max_features"],
        ensemble_min_votes=exp_cfg["ensemble_min_votes"],
    )
    logger.info("simpler_anomaly: {} time windows", metrics.get("n_windows", 0))
    if not df.empty:
        df.to_csv(session.intermediate_dir / "window_anomalies.csv", index=False)
    session.record_phase("anomaly_detection", metrics)

    payload = build_anomaly_payload(df, buckets, window_minutes=exp_cfg["window_minutes"])
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session
