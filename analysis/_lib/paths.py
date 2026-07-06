"""Resolve LogGuard project root and standard analysis paths."""

from __future__ import annotations

from pathlib import Path


def find_project_root() -> Path:
    """Prefer cwd when it looks like the LogGuard repo; else walk up from this file."""
    candidates = [Path.cwd().resolve(), Path(__file__).resolve().parents[2]]
    seen: set[Path] = set()
    for start in candidates:
        p = start
        for _ in range(10):
            if p in seen:
                break
            seen.add(p)
            if (p / "pyproject.toml").is_file() and (p / "analysis" / "leaderboard.py").is_file():
                return p
            if p.parent == p:
                break
            p = p.parent
    return Path.cwd().resolve()


PROJECT_ROOT = find_project_root()
RESULTS_ROOT = PROJECT_ROOT / "results"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
LEADERBOARD_CSV = ANALYSIS_DIR / "leaderboard.csv"
PLOTS_DIR = ANALYSIS_DIR / "plots"
REPORTS_DIR = ANALYSIS_DIR / "reports"
