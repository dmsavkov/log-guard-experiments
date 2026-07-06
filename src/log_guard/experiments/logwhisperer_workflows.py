"""LogWhisperer-style workflow variants (custom prompts, no PyPI package on Windows)."""

from dataclasses import asdict

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.log_filter import filter_log_lines
from log_guard.session import ExperimentSession
from prompts import distiller_system, logwhisperer_metrics, logwhisperer_security, logwhisperer_summarize

_PROMPTS = {
    "summarize": logwhisperer_summarize,
    "metrics": logwhisperer_metrics,
    "security": logwhisperer_security,
    "distill": distiller_system,
}


def _run_logwhisperer_prompt_variant(
    exp_id: str,
    exp_cfg: dict,
    *,
    prompt_key: str,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary)
    if exp_cfg.get("use_log_filter", True):
        filtered, stats = filter_log_lines(lines)
        session.record_phase("filter", asdict(stats))
        payload = "\n".join(filtered)
    else:
        payload = "\n".join(lines)

    system = _PROMPTS[prompt_key]
    user_prefix = (
        "Distill the following log content:"
        if prompt_key == "distill"
        else "Summarize the following log file:"
    )
    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=system,
        user_prefix=user_prefix,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session


def run_logwhisperer_phi(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return _run_logwhisperer_prompt_variant("logwhisperer_phi", exp_cfg, prompt_key="summarize", **kwargs)


def run_logwhisperer_phi_metrics(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return _run_logwhisperer_prompt_variant("logwhisperer_phi_metrics", exp_cfg, prompt_key="metrics", **kwargs)


def run_logwhisperer_phi_security(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return _run_logwhisperer_prompt_variant("logwhisperer_phi_security", exp_cfg, prompt_key="security", **kwargs)


def run_logwhisperer_phi_distill(exp_cfg: dict, **kwargs) -> ExperimentSession:
    return _run_logwhisperer_prompt_variant("logwhisperer_phi_distill", exp_cfg, prompt_key="distill", **kwargs)
