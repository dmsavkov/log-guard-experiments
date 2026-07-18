"""Thin CLI: compare historical passive-zero board (uses analysis._lib.tb_run_audit)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis._lib.tb_run_audit import (  # noqa: E402
    apple_to_apple,
    summarize_run,
    write_json,
)

RUNS = {
    "baseline_gemini_best": ("baseline_gemini", "20260708T162154Z"),
    "passive_0pass": ("v23_full_pipe_baseline_v3", "20260717T165341Z"),
    "active_0pass": ("v23_active_cli_baseline_v3", "20260717T134521Z"),
}

FOCUS = [
    "build-pmars",
    "cobol-modernization",
    "log-summary-date-ranges",
    "modernize-scientific-stack",
    "nginx-request-logging",
    "regex-log",
]


def main() -> None:
    loaded = {k: summarize_run(*v) for k, v in RUNS.items()}
    aa = apple_to_apple(loaded["baseline_gemini_best"], loaded["passive_0pass"], tasks=FOCUS)
    path = write_json(
        "compare_passive_zero_refactored.json",
        {"summaries": loaded, "apple_to_apple": aa},
    )
    for name, s in loaded.items():
        print(
            name,
            f"passed={s['tasks_passed']}/{s['tasks_total']}",
            s["outcomes"],
            "exc",
            s["exception_counts"],
        )
    print("wrote", path)


if __name__ == "__main__":
    main()
