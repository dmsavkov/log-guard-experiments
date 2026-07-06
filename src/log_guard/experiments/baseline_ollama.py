from dataclasses import asdict

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.log_filter import filter_log_lines
from log_guard.session import ExperimentSession


def _prepare_payload(
    session: ExperimentSession,
    exp_cfg: dict,
    preliminary: bool,
) -> str:
    lines, _ = load_lines(preliminary)
    if exp_cfg.get("use_log_filter"):
        filtered, stats = filter_log_lines(lines)
        session.record_phase("filter", asdict(stats))
        session.save_intermediate("filtered_log.txt", "\n".join(filtered))
        return "\n".join(filtered)
    return "\n".join(lines)


def run_baseline_ollama_phi(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "baseline_ollama_phi"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    payload = _prepare_payload(session, exp_cfg, preliminary)
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session


def run_baseline_ollama_llama32(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "baseline_ollama_llama32"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    payload = _prepare_payload(session, exp_cfg, preliminary)
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session


def run_baseline_ollama_phi_v2(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    """Filtered phi3 with raised num_ctx (v0.3 retry)."""
    exp_id = "baseline_ollama_phi_v2"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    payload = _prepare_payload(session, exp_cfg, preliminary)
    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session


def run_baseline_ollama_llama32_v2(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "baseline_ollama_llama32_v2"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    payload = _prepare_payload(session, exp_cfg, preliminary)
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session
