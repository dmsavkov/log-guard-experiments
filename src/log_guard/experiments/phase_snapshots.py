"""Save numbered intermediate line snapshots after each pipeline phase."""

from __future__ import annotations

from log_guard.session import ExperimentSession


def save_phase_lines(session: ExperimentSession, filename: str, lines: list[str]) -> None:
    session.save_intermediate(filename, "\n".join(lines))
