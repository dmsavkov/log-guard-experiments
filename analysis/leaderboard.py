"""Build CSV leaderboard and summary plots from results/**/metrics.json."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow `python analysis/leaderboard.py` without `-m` or uv.
if __name__ == "__main__" and (pkg := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, pkg)

import pandas as pd
from loguru import logger

from analysis._lib.artifacts import DEFAULT_RESULTS_ROOT, discover_run_dirs, load_run
from analysis._lib.metrics import leaderboard_row
from analysis._lib.terminal_bench_metrics import is_terminal_bench_run, terminal_bench_row
from analysis._lib.paths import ANALYSIS_DIR, LEADERBOARD_CSV, PLOTS_DIR, PROJECT_ROOT
from analysis._lib.plots import write_comparison_plots
from analysis._lib.project_config import (
    LEADERBOARD_COLS,
    LEADERBOARD_COLS_ESSENTIAL,
    LOG_GUARD_CONFIG,
    PRIMARY_RANKING_METRIC,
)


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_leaderboard(
    results_root: Path,
    *,
    last_updated: str | None = None,
    topic: str | None = None,
    compact: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_dir in discover_run_dirs(results_root):
        run = load_run(run_dir, results_root)
        if run is None:
            continue
        if run.config.get("multi_eval_subrun"):
            continue
        if topic and run.topic != topic:
            continue
        phases = run.metrics.get("phases")
        if not isinstance(phases, dict):
            logger.warning("Incomplete run (no phases): {}", run.rel_path)
            continue

        if is_terminal_bench_run(run.metrics):
            rows.append(
                terminal_bench_row(
                    topic=run.topic,
                    experiment=run.experiment,
                    run_timestamp=run.run_timestamp,
                    run_dir=run.rel_path,
                    config=run.config,
                    metrics=run.metrics,
                    last_updated=last_updated,
                )
            )
            continue

        judge = phases.get("judge")
        if not isinstance(judge, dict) or judge.get("overall_score") is None:
            logger.warning("Incomplete run (no judge overall_score): {}", run.rel_path)
            continue
        rows.append(
            leaderboard_row(
                topic=run.topic,
                experiment=run.experiment,
                run_timestamp=run.run_timestamp,
                run_dir=run.rel_path,
                run_dir_path=run.run_dir,
                config=run.config,
                metrics=run.metrics,
                last_updated=last_updated,
            )
        )

    cols = LEADERBOARD_COLS_ESSENTIAL if compact else LEADERBOARD_COLS
    if not rows:
        logger.warning("No completed runs found; writing empty leaderboard")
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows)
    present = [c for c in cols if c in df.columns]
    df = df[present]

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].round(2)

    sort_cols = [c for c in (PRIMARY_RANKING_METRIC, "tb_resolution_rate", "run_timestamp") if c in df.columns]
    if not sort_cols:
        return df
    ascending = [False] * len(sort_cols)
    if "run_timestamp" in sort_cols:
        ascending[sort_cols.index("run_timestamp")] = False
    return df.sort_values(by=sort_cols, ascending=ascending, na_position="last")


def update_leaderboard(
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    csv_path: Path = LEADERBOARD_CSV,
    plots_dir: Path = PLOTS_DIR,
    write_csv: bool = True,
    write_plot_files: bool = True,
    k: int = 15,
    strict: bool = False,
    topic: str | None = None,
    compact: bool = False,
) -> pd.DataFrame:
    ts = datetime.now().isoformat(timespec="seconds")
    commit = _git_commit_hash()
    logger.info("Leaderboard scan at {} (git={})", ts, commit or "unknown")

    df = build_leaderboard(results_root, last_updated=ts, topic=topic, compact=compact)
    if strict and df.empty:
        raise SystemExit("No completed runs with judge metrics found (--strict)")

    if write_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        n_dirs = df["run_dir"].nunique() if not df.empty and "run_dir" in df.columns else 0
        logger.info("Updated {} ({} rows from {} run dirs)", csv_path, len(df), n_dirs)

    if write_plot_files:
        # Plots always use full metrics; rebuild wide frame when compact CSV requested.
        plot_df = (
            build_leaderboard(results_root, topic=topic, compact=False)
            if compact
            else df
        )
        write_comparison_plots(plot_df, plots_dir, k=k)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/update LogGuard experiment leaderboard.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", "--csv", dest="csv", type=Path, default=LEADERBOARD_CSV)
    parser.add_argument("--output-dir", type=Path, default=None, help="Alias: sets CSV + plots parent dir")
    parser.add_argument("--plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("-k", type=int, default=15, help="Top-k runs per comparison plot")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if no completed runs")
    parser.add_argument("--topic", type=str, default=None, help="Filter to topic (e.g. v0.2)")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="CSV with essential columns only (plots still use full metrics)",
    )
    args = parser.parse_args()

    csv_path = args.csv
    plots_dir = args.plots_dir
    if args.output_dir is not None:
        csv_path = args.output_dir / "leaderboard.csv"
        plots_dir = args.output_dir / "plots"

    df = update_leaderboard(
        results_root=args.results_root,
        csv_path=csv_path,
        plots_dir=plots_dir,
        write_plot_files=not args.no_plots,
        k=args.k,
        strict=args.strict,
        topic=args.topic,
        compact=args.compact,
    )

    if not df.empty:
        metric = (
            "tb_resolution_rate"
            if args.topic == "terminal_bench" and "tb_resolution_rate" in df.columns
            else LOG_GUARD_CONFIG.primary_ranking_metric
        )
        if metric in df.columns:
            best = df.sort_values(by=metric, ascending=False, na_position="last").iloc[0]
            logger.info(
                "Best run: {} {}={} ({})",
                best.get("experiment"),
                metric,
                best.get(metric),
                best.get("run_dir"),
            )
        elif "judge_overall_score" in df.columns:
            metric = LOG_GUARD_CONFIG.primary_ranking_metric
            best = df.sort_values(by=metric, ascending=False, na_position="last").iloc[0]
            logger.info(
                "Best run: {} {}={}/15 verdict={} ({})",
                best.get("experiment"),
                metric,
                best.get(metric),
                best.get("judge_verdict"),
                best.get("run_dir"),
            )
        if "score_above_threshold" in df.columns:
            above = df[df["score_above_threshold"] == True]  # noqa: E712
            logger.info(
                "{} runs with {} > {}",
                len(above),
                metric,
                LOG_GUARD_CONFIG.score_highlight_threshold,
            )


if __name__ == "__main__":
    main()
