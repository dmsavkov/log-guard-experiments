"""Focused comparison plots for LogGuard leaderboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from analysis._lib.project_config import JUDGE_CRITERIA, SCORE_HIGHLIGHT_THRESHOLD

# Softer palette for the main plot.
INPUT_COLOR = "#8cb4d9"
OUTPUT_COLOR = "#e8b896"
INPUT_LINE = "#6a9bc3"
OUTPUT_LINE = "#d4a574"
TIME_CMAP = "YlGnBu"


def _label_for_plot(row: pd.Series) -> str:
    experiment = str(row.get("experiment", ""))
    ts = str(row.get("run_timestamp", ""))
    short_ts = ts.replace("T", " ").split(".")[0][-8:] if ts else ""
    return f"{experiment}\n{short_ts}" if short_ts else experiment


def _score_color(value: float) -> str:
    return "#7cb87c" if value > SCORE_HIGHLIGHT_THRESHOLD else "#d98888"


def plot_overall_scores(df: pd.DataFrame, out_path: Path, *, k: int = 20) -> None:
    if df.empty or "judge_overall_score" not in df.columns:
        logger.warning("Skipping overall score plot — no data")
        return
    plot_df = (
        df.dropna(subset=["judge_overall_score"])
        .sort_values(by=["judge_overall_score", "run_timestamp"], ascending=[False, False], na_position="last")
        .head(k)
    )
    if plot_df.empty:
        return
    labels = [_label_for_plot(row) for _, row in plot_df.iterrows()]
    values = plot_df["judge_overall_score"].astype(float).tolist()
    colors = [_score_color(v) for v in values]
    fig_h = max(4.0, 0.45 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(range(len(plot_df)), values, color=colors, alpha=0.85)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"judge_overall_score (green if > {SCORE_HIGHLIGHT_THRESHOLD})")
    ax.set_title("Judge overall score (best first)")
    ax.axvline(SCORE_HIGHLIGHT_THRESHOLD, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 15)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Wrote {}", out_path)


def plot_criteria_heatmap(df: pd.DataFrame, out_path: Path, *, k: int = 20) -> None:
    cols = [f"judge_{c}" for c in JUDGE_CRITERIA if f"judge_{c}" in df.columns]
    if df.empty or not cols:
        return
    plot_df = (
        df.dropna(subset=["judge_overall_score"])
        .sort_values(by=["judge_overall_score", "run_timestamp"], ascending=[False, False], na_position="last")
        .head(k)
    )
    if plot_df.empty:
        return
    matrix = plot_df[cols].astype(float).values
    labels = [_label_for_plot(row) for _, row in plot_df.iterrows()]
    fig_h = max(4.0, 0.4 * len(plot_df) + 2)
    fig, ax = plt.subplots(figsize=(8, fig_h))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.removeprefix("judge_") for c in cols], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not pd.isna(val):
                ax.text(j, i, f"{int(val)}", ha="center", va="center", fontsize=8, color="black")
    ax.set_title("Judge criteria (rows sorted by overall score)")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Wrote {}", out_path)


def plot_main(df: pd.DataFrame, out_path: Path) -> None:
    """Main plot: executor tokens vs judge score; dot color = log10(pipeline ms), judge excluded."""
    needed = {"judge_overall_score", "executor_input_tokens", "executor_output_tokens", "pipeline_elapsed_sec"}
    if df.empty or not needed.issubset(df.columns):
        logger.warning("Skipping main plot — missing columns")
        return

    plot_df = df.dropna(subset=["judge_overall_score"]).copy()
    plot_df = plot_df[
        plot_df["executor_input_tokens"].notna() | plot_df["executor_output_tokens"].notna()
    ]
    if plot_df.empty:
        logger.warning("Skipping main plot — no token data")
        return

    plot_df = plot_df.sort_values(
        by=["judge_overall_score", "run_timestamp"], ascending=[True, False], na_position="last"
    )
    x = plot_df["judge_overall_score"].astype(float).values
    y_in = plot_df["executor_input_tokens"].astype(float).values
    y_out = plot_df["executor_output_tokens"].astype(float).values
    pipeline_ms = (plot_df["pipeline_elapsed_sec"].astype(float) * 1000.0).clip(lower=1.0).values

    vmin = max(float(np.nanmin(pipeline_ms)), 1.0)
    vmax = max(float(np.nanmax(pipeline_ms)), vmin * 10)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(16, 8))
    for xi, yi_in, yi_out, t_ms in zip(x, y_in, y_out, pipeline_ms, strict=True):
        if pd.notna(yi_in):
            ax.scatter(
                xi, yi_in, c=[t_ms], cmap=TIME_CMAP, norm=norm,
                marker="o", s=90, edgecolors=INPUT_COLOR, linewidths=1.4, zorder=3, alpha=0.92,
            )
        if pd.notna(yi_out):
            ax.scatter(
                xi, yi_out, c=[t_ms], cmap=TIME_CMAP, norm=norm,
                marker="^", s=90, edgecolors=OUTPUT_COLOR, linewidths=1.4, zorder=3, alpha=0.92,
            )

    valid_in = plot_df["executor_input_tokens"].notna()
    valid_out = plot_df["executor_output_tokens"].notna()
    if valid_in.any():
        ax.plot(x[valid_in], y_in[valid_in], color=INPUT_LINE, alpha=0.55, linestyle="-", linewidth=1.8, zorder=2)
    if valid_out.any():
        ax.plot(x[valid_out], y_out[valid_out], color=OUTPUT_LINE, alpha=0.55, linestyle="-", linewidth=1.8, zorder=2)

    for xi, yi, name in zip(x, y_in, plot_df["experiment"], strict=True):
        if pd.notna(yi):
            ax.annotate(str(name), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7, alpha=0.75)

    sm = plt.cm.ScalarMappable(cmap=TIME_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("pipeline elapsed (ms, log scale; judge excluded)")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=INPUT_COLOR, markeredgecolor=INPUT_COLOR, markersize=9, label="executor input tokens"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OUTPUT_COLOR, markeredgecolor=OUTPUT_COLOR, markersize=9, label="executor output tokens"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_xlabel("judge_overall_score")
    ax.set_ylabel("executor tokens (words when estimated)")
    ax.set_title("Tokens vs judge score (color = pipeline time, judge excluded)")
    ax.set_xlim(-0.5, 15.5)
    ax.grid(True, alpha=0.25, linestyle=":")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Wrote {}", out_path)


def write_comparison_plots(df: pd.DataFrame, plots_dir: Path, *, k: int = 15) -> None:
    if df.empty:
        logger.warning("Skipping plots — leaderboard is empty")
        return
    compare_dir = plots_dir / "compare"
    plot_main(df, compare_dir / "main.png")
    plot_overall_scores(df, compare_dir / "judge_overall_score.png", k=k)
    plot_criteria_heatmap(df, compare_dir / "judge_criteria_heatmap.png", k=k)
