"""Lightweight session stand-in for stateless compress_terminal_stdout."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class PhaseSink:
    """Records pipeline phases in memory; no filesystem writes."""

    def __init__(self) -> None:
        self.phases: dict[str, Any] = {}

    def record_phase(self, phase: str, payload: dict[str, Any]) -> None:
        self.phases[phase] = payload

    def save_intermediate(self, name: str, content: str) -> Path:
        return Path(name)

    def save_distillation(self, text: str) -> None:
        pass
