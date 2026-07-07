"""Stateless per-step stdout compression for live Terminal-Bench interception."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from log_guard.experiments.compression_v021 import (
    _assembly_kwargs,
    _build_user_prefix,
    _resolve_prompt,
)
from log_guard.experiments.post_distill_assembly import assemble_output
from log_guard.pipeline.v23_runner import run_v23_stages
from log_guard.preprocess.pipe_config import allows_llm
from log_guard.preprocess.value_store import records_to_store
from log_guard.terminal_bench.distill import distill_with_retries
from log_guard.terminal_bench.phase_sink import PhaseSink


@dataclass
class CompressResult:
    compressed: str
    route: str
    distill_called: bool
    raw_chars: int
    compressed_chars: int
    latency_ms: float
    phases: dict[str, Any] = field(default_factory=dict)
    distill_tokens: dict[str, int | None] | None = None
    values: dict[str, Any] = field(default_factory=dict)


def _exp_cfg_for_architecture(architecture: str, exp_cfg: dict | None) -> dict:
    if exp_cfg is not None:
        return dict(exp_cfg)
    if architecture == "baseline_gemini":
        return {}
    if architecture == "v23_full_pipe_baseline_v3":
        from log_guard.lg.v23_config import build_v23_full_pipe_baseline_v3_cfg

        return build_v23_full_pipe_baseline_v3_cfg()
    raise ValueError(f"Unknown architecture: {architecture}")


class _SinkSession:
    """Adapt PhaseSink to PipelineSession without filesystem writes."""

    def __init__(self, sink: PhaseSink) -> None:
        self._sink = sink
        self._distillation = ""

    def record_phase(self, phase: str, payload: dict[str, Any]) -> None:
        self._sink.record_phase(phase, payload)

    def save_intermediate(self, name: str, content: str) -> str:
        return name

    def save_distillation(self, text: str) -> None:
        self._distillation = text


def compress_terminal_stdout(
    raw: str,
    architecture: str = "v23_full_pipe_baseline_v3",
    *,
    exp_cfg: dict | None = None,
    parser_model: str | None = None,
    preliminary: bool = True,
    dry_run: bool = False,
) -> CompressResult:
    """Stateless compression immediately after execute_bash_command()."""
    t0 = time.perf_counter()
    raw_chars = len(raw)

    if architecture == "baseline_gemini" or not raw.strip():
        return CompressResult(
            compressed=raw,
            route="passthrough",
            distill_called=False,
            raw_chars=raw_chars,
            compressed_chars=raw_chars,
            latency_ms=(time.perf_counter() - t0) * 1000,
            values={},
        )

    exp_cfg = _exp_cfg_for_architecture(architecture, exp_cfg)
    if parser_model:
        exp_cfg = {**exp_cfg, "model": parser_model}
    sink = PhaseSink()
    session = _SinkSession(sink)
    lines = raw.splitlines()

    stages = run_v23_stages(
        session,
        lines,
        exp_cfg,
        raw_for_time=list(lines),
        preliminary=preliminary,
        dry_run=dry_run,
    )
    force_llm = bool(exp_cfg.get("force_llm"))
    asm = _assembly_kwargs(
        exp_cfg,
        records=stages.records,
        trace_records=stages.trace_records,
        extracted_lines=stages.extracted_lines,
        block_boundaries=stages.block_boundaries,
    )

    def _assembled_output(payload: str) -> str:
        return assemble_output(payload, **asm)

    out = ""
    distill_called = False
    distill_tokens: dict[str, int | None] | None = None

    if stages.early_exit or dry_run or not allows_llm(stages.pipe_route, force_llm=force_llm):
        reason = stages.early_reason if stages.early_exit else (
            "dry_run_full_route" if dry_run else f"length_route_{stages.pipe_route.value}"
        )
        out = _assembled_output(stages.payload)
        sink.record_phase("distill", {"skipped": True, "reason": reason, "output_chars": len(out)})
    elif allows_llm(stages.pipe_route, force_llm=force_llm):
        max_retries = 3 if preliminary else 10
        user_prefix = _build_user_prefix(exp_cfg)
        distilled, distill_tokens, _ms = distill_with_retries(
            model=exp_cfg["model"],
            system=_resolve_prompt(exp_cfg),
            user=f"{user_prefix}\n\n{stages.payload}",
            temperature=float(exp_cfg.get("temperature", 0.2)),
            max_retries=max_retries,
        )
        out = assemble_output(distilled, **asm)
        distill_called = True
        sink.record_phase(
            "distill",
            {"model": exp_cfg["model"], "tokens": distill_tokens, "output_chars": len(out)},
        )
        logger.info(
            "Inner distill route={} {} -> {} chars",
            stages.pipe_route.value,
            raw_chars,
            len(out),
        )

    all_records = list(stages.records) + list(stages.trace_records)
    values = records_to_store(all_records) if all_records else {}

    latency_ms = (time.perf_counter() - t0) * 1000
    return CompressResult(
        compressed=out,
        route=stages.pipe_route.value,
        distill_called=distill_called,
        raw_chars=raw_chars,
        compressed_chars=len(out),
        latency_ms=latency_ms,
        phases=sink.phases,
        distill_tokens=distill_tokens,
        values=values,
    )
