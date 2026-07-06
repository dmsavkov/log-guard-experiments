from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.experiments.drain import build_drain_payload, mine_drain, save_drain_artifacts
from log_guard.log_filter import filter_log_lines
from log_guard.preprocess.anomaly import (
    bucket_lines_by_window,
    build_anomaly_payload,
    detect_window_anomalies,
)
from log_guard.session import ExperimentSession


def run_drain_simpler_anomaly(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "drain_simpler_anomaly"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, raw_lines = load_lines(preliminary)

    _, clusters = mine_drain(lines, exp_cfg)
    save_drain_artifacts(session, clusters)
    drain_part = build_drain_payload(lines, clusters, top_n=exp_cfg["drain_top_n"], manifest_lines=0)

    window_sec = exp_cfg["window_minutes"] * 60
    buckets = bucket_lines_by_window(raw_lines, window_sec)
    df, buckets, anomaly_metrics = detect_window_anomalies(
        buckets,
        window_minutes=exp_cfg["window_minutes"],
        tfidf_max_features=exp_cfg["tfidf_max_features"],
        ensemble_min_votes=exp_cfg["ensemble_min_votes"],
    )
    if not df.empty:
        df.to_csv(session.intermediate_dir / "window_anomalies.csv", index=False)
    session.record_phase("anomaly_detection", anomaly_metrics)

    anomaly_part = build_anomaly_payload(df, buckets, window_minutes=exp_cfg["window_minutes"])
    payload = drain_part + "\n\n" + anomaly_part
    logger.info("{} combined payload: {} chars", exp_id, len(payload))
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session


def run_drain_filtered_variant(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    from log_guard.experiments.drain import run_drain_pipeline

    lines, _ = load_lines(preliminary)
    filtered, stats = filter_log_lines(lines)
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    session.record_phase("filter", asdict(stats))
    session.save_intermediate("filtered_log.txt", "\n".join(filtered))
    # Re-use drain pipeline artifacts on filtered lines
    _, clusters = mine_drain(filtered, exp_cfg)
    save_drain_artifacts(session, clusters)
    payload = build_drain_payload(filtered, clusters, top_n=exp_cfg["drain_top_n"], manifest_lines=0)
    logger.info("{} payload: {} chars (filtered {}→{})", exp_id, len(payload), stats.input_lines, stats.output_lines)
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session


def run_drain_filtered_lowsim(exp_cfg: dict, *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
    return run_drain_filtered_variant("drain_filtered_lowsim", exp_cfg, preliminary=preliminary, dry_run=dry_run)


def run_drain_filtered_masks(exp_cfg: dict, *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
    return run_drain_filtered_variant("drain_filtered_masks", exp_cfg, preliminary=preliminary, dry_run=dry_run)
