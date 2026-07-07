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

    def model_post_init(self, __context: Any) -> None:
        if not self.raw_chars:
            object.__setattr__(self, "raw_chars", len(self.raw_stdout))
        if not self.compressed_chars:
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
    seed: int = 42
