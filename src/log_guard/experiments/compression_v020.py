"""v0.20: output-format isolation — same cleaned log payload, different distiller prompts."""

from __future__ import annotations

from dataclasses import asdict

from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.session import ExperimentSession
from prompts import (
    distiller_chrono_steps,
    distiller_compact,
    distiller_event,
    distiller_event_brief,
    distiller_json,
    distiller_minimal,
    distiller_stream,
    distiller_stream_noun,
    distiller_stream_sao,
    distiller_stream_state,
    distiller_stream_steps,
    distiller_stream_telemetry,
    distiller_system,
    distiller_ultra_brief,
    distiller_ultra_compact,
)

# prompt_key → system prompt; only variable across v0.20 experiments.
_PROMPTS = {
    "default": distiller_system,
    "summary": distiller_system,
    "minimal": distiller_minimal,
    "minimal_compact": distiller_compact,
    "ultra": distiller_ultra_compact,
    "ultra_brief": distiller_ultra_brief,
    "json": distiller_json,
    "chrono": distiller_chrono_steps,
    "stream": distiller_stream,
    "stream_telemetry": distiller_stream_telemetry,
    "stream_steps": distiller_stream_steps,
    "stream_state": distiller_stream_state,
    "stream_noun": distiller_stream_noun,
    "stream_sao": distiller_stream_sao,
    "event_brief": distiller_event_brief,
    "event": distiller_event,
}


def _resolve_prompt(exp_cfg: dict) -> str:
    return _PROMPTS.get(exp_cfg.get("prompt_key", "default"), distiller_system)


def run_compression_v020(
    exp_id: str,
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    lines, _ = load_lines(preliminary, exp_cfg)

    if not exp_cfg.get("skip_filter", True):
        from log_guard.log_filter import filter_log_lines

        lines, fs = filter_log_lines(lines)
        session.record_phase("filter", asdict(fs))

    payload = "\n".join(lines)
    session.save_intermediate("compressed_payload.txt", payload)
    logger.info("{} payload: {} chars (prompt_key={})", exp_id, len(payload), exp_cfg.get("prompt_key"))

    _distill_and_judge(
        session,
        exp_cfg=exp_cfg,
        user_payload=payload,
        system=_resolve_prompt(exp_cfg),
        user_prefix=str(exp_cfg.get("user_prefix", "Distill the following log content:")),
        preliminary=preliminary,
        dry_run=dry_run,
    )
    return session
