"""Append-only trajectory.jsonl writer (one file per task run)."""

from __future__ import annotations

import json
from pathlib import Path

from log_guard.terminal_bench.models import TrajectoryStep


def append_trajectory_step(path: Path, step: TrajectoryStep) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(step.model_dump_json())
        f.write("\n")


def read_trajectory(path: Path) -> list[TrajectoryStep]:
    if not path.is_file():
        return []
    steps: list[TrajectoryStep] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            steps.append(TrajectoryStep.model_validate_json(line))
    return steps
