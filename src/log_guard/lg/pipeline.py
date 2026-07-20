"""v23 pipeline wrapper with mandatory raw fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from log_guard.experiments.compression_v021 import (
    _assembly_kwargs,
    _build_user_prefix,
    _resolve_prompt,
    _save_passthrough,
)
from log_guard.experiments.post_distill_assembly import assemble_output
from log_guard.io_config import llm_summarization_enabled
from log_guard.lg.preprocess_input import prepare_log_lines
from log_guard.lg.session import LgRunSession
from log_guard.lg.v23_config import build_v23_full_pipe_baseline_v3_cfg
from log_guard.pipeline.v23_runner import run_v23_stages
from log_guard.preprocess.pipe_config import allows_llm
from log_guard.preprocess.value_store import records_to_store
from log_guard.terminal_bench.distill import distill_with_retries


@dataclass
class LgCompressResult:
    compressed: str
    route: str
    distill_called: bool
    raw_chars: int
    compressed_chars: int
    latency_ms: float
    phases: dict[str, Any] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)


def compress_for_lg(
    raw: str,
    run_id: str,
    *,
    dry_run: bool = False,
    preliminary: bool = False,
) -> LgCompressResult:
    """Run canonical v23 pipeline; on failure return raw unchanged (spec §7.2)."""
    t0 = time.perf_counter()
    raw_chars = len(raw)
    exp_cfg = {
        **build_v23_full_pipe_baseline_v3_cfg(),
        "skip_judge": True,
        "skip_judge_reason": "lg_cli",
    }

    if not raw.strip():
        return LgCompressResult(
            compressed=raw,
            route="passthrough",
            distill_called=False,
            raw_chars=raw_chars,
            compressed_chars=raw_chars,
            latency_ms=0.0,
        )

    session = LgRunSession(run_id)
    try:
        lines, raw_for_time = prepare_log_lines(raw)
        stages = run_v23_stages(
            session,
            lines,
            exp_cfg,
            raw_for_time=raw_for_time,
            preliminary=preliminary,
            dry_run=dry_run,
        )

        if stages.early_exit:
            _save_passthrough(
                session,  # type: ignore[arg-type]
                stages.payload,
                reason=stages.early_reason,
                exp_cfg=exp_cfg,
                records=stages.records,
                trace_records=stages.trace_records,
                extracted_lines=stages.extracted_lines,
                block_boundaries=stages.block_boundaries,
                preliminary=preliminary,
                dry_run=dry_run,
            )
            out = session.distillation or assemble_output(
                stages.payload,
                **_assembly_kwargs(
                    exp_cfg,
                    records=stages.records,
                    trace_records=stages.trace_records,
                    extracted_lines=stages.extracted_lines,
                    block_boundaries=stages.block_boundaries,
                ),
            )
            session.save_phases_json()
            return _result(session, out, raw_chars, t0, distill_called=False)

        skip_distill = dry_run or not llm_summarization_enabled()
        if skip_distill:
            reason = "dry_run_full_route" if dry_run else "llm_summarization_disabled"
            _save_passthrough(
                session,  # type: ignore[arg-type]
                stages.payload,
                reason=reason,
                exp_cfg=exp_cfg,
                records=stages.records,
                trace_records=stages.trace_records,
                extracted_lines=stages.extracted_lines,
                block_boundaries=stages.block_boundaries,
                preliminary=preliminary,
                dry_run=dry_run,
            )
            out = session.distillation
            session.save_phases_json()
            return _result(session, out, raw_chars, t0, distill_called=False)

        force_llm = bool(exp_cfg.get("force_llm"))
        if not allows_llm(stages.pipe_route, force_llm=force_llm):
            _save_passthrough(
                session,  # type: ignore[arg-type]
                stages.payload,
                reason=f"length_route_{stages.pipe_route.value}",
                exp_cfg=exp_cfg,
                records=stages.records,
                trace_records=stages.trace_records,
                extracted_lines=stages.extracted_lines,
                block_boundaries=stages.block_boundaries,
                preliminary=preliminary,
                dry_run=False,
            )
            out = session.distillation
            session.save_phases_json()
            return _result(session, out, raw_chars, t0, distill_called=False)

        asm = _assembly_kwargs(
            exp_cfg,
            records=stages.records,
            trace_records=stages.trace_records,
            extracted_lines=stages.extracted_lines,
            block_boundaries=stages.block_boundaries,
        )
        max_retries = 3
        user_prefix = _build_user_prefix(exp_cfg)
        try:
            distilled, tokens, _ms = distill_with_retries(
                model=exp_cfg["model"],
                system=_resolve_prompt(exp_cfg),
                user=f"{user_prefix}\n\n{stages.payload}",
                temperature=float(exp_cfg.get("temperature", 0.2)),
                max_retries=max_retries,
            )
            out = assemble_output(distilled, **asm)
        except Exception as exc:
            logger.warning("Distill failed after {} retries, returning unsummarized: {}", max_retries, exc)
            out = assemble_output(stages.payload, **asm)
            tokens = None
            distill_called = False
            session.record_phase("distill", {"failed": True, "error": str(exc)})
            session.save_distillation(out)
            session.save_phases_json()
            return _result(session, out, raw_chars, t0, distill_called=False)
        session.save_distillation(out)
        session.record_phase(
            "distill",
            {"model": exp_cfg["model"], "tokens": tokens, "output_chars": len(out)},
        )
        session.save_phases_json()
        return _result(session, out, raw_chars, t0, distill_called=True)

    except Exception as exc:
        logger.warning("Pipeline failed, falling back to raw: {}", exc)
        return LgCompressResult(
            compressed=raw,
            route="fallback",
            distill_called=False,
            raw_chars=raw_chars,
            compressed_chars=raw_chars,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


def _result(
    session: LgRunSession,
    out: str,
    raw_chars: int,
    t0: float,
    *,
    distill_called: bool,
) -> LgCompressResult:
    route_phase = session.phases.get("length_route", {})
    all_records = []
    values: dict[str, Any] = {}
    values_path = session.intermediate_dir / "extracted_values.json"
    if values_path.is_file():
        import json

        values = json.loads(values_path.read_text(encoding="utf-8"))
    return LgCompressResult(
        compressed=out,
        route=str(route_phase.get("route", "unknown")),
        distill_called=distill_called,
        raw_chars=raw_chars,
        compressed_chars=len(out),
        latency_ms=(time.perf_counter() - t0) * 1000,
        phases=session.phases,
        values=values,
    )
