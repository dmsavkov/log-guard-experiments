"""Pydantic models for Terminal-Bench trajectory and run metadata."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TrajectoryStep(BaseModel):
    """One agent step — single JSONL line per bash execution."""

    step: int
    command: str
    raw_stdout: str
    compressed_stdout: str
    compression_route: str | None = None
    distill_called: bool = False
    compression_latency_ms: float = 0.0
    raw_chars: int = 0
    compressed_chars: int = 0
    architecture: str = ""
    compression_mode: str = "passive"
    lg_invoked: bool = False
    lg_run_id: str | None = None
    # True pipeline sizes from LOGGUARD_HOME/<id>/meta.json (active-cli only).
    # Agent-visible stdout is already compressed; do not use len(raw_stdout) for metrics.
    lg_raw_chars: int | None = None
    lg_compressed_chars: int | None = None

    def model_post_init(self, __context: Any) -> None:
        # Auto-fill from stdout only when no explicit sizes and no lg meta were provided.
        # lg_raw_chars=0 is a valid empty pipeline output and must not be overwritten.
        if self.raw_chars == 0 and self.lg_raw_chars is None:
            object.__setattr__(self, "raw_chars", len(self.raw_stdout))
        if self.compressed_chars == 0 and self.lg_compressed_chars is None:
            object.__setattr__(self, "compressed_chars", len(self.compressed_stdout))


class TerminalBenchTaskResult(BaseModel):
    task_name: str
    passed: bool | None = None
    steps: int = 0
    trajectory_path: str = ""


class TerminalBenchRunConfig(BaseModel):
    architecture: str
    dataset: str = "terminal-bench/terminal-bench-2-1"
    tasks: list[str] = Field(default_factory=list)
    preliminary: bool = True
    dry_run: bool = False
    model: str = "gemini-3.1-flash-lite"
    parser_model: str | None = None
    n_concurrent: int = 1
    k_attempts: int = 1
    hypotheses: list[str] = Field(default_factory=list)
    compression_mode: str = "passive"
    seed: int = 42
