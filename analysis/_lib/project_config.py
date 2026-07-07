"""LogGuard-specific analysis configuration."""

from __future__ import annotations

from dataclasses import dataclass

JUDGE_CRITERIA = (
    "time_to_read",
    "concision",
    "faithfulness",
    "error_coverage",
    "completeness",
)

# Pipeline = all experiment phases except judge.
PIPELINE_PHASES = ("filter", "drain", "anomaly", "map", "distill", "reduce")

PRIMARY_RANKING_METRIC = "judge_overall_score"
SCORE_HIGHLIGHT_THRESHOLD = 5
DEFAULT_BASELINE_EXPERIMENT = "baseline_filtered"
RESULTS_PREFIX = "results"

LEADERBOARD_COLS_ESSENTIAL = [
    "topic",
    "experiment",
    "eval_id",
    "judge_overall_score",
    "dataset",
    "executor_input_tokens",
    "executor_output_tokens",
    "log_input_chars",
    "judge_faithfulness",
    "judge_error_coverage",
    "judge_completeness",
    "judge_time_to_read",
    "judge_concision",
    "executor_tokens_source",
    "pipeline_elapsed_sec",
    "distilled_chars",
    "executor_model",
    "executor_backend",
    "run_dir",
    "run_timestamp",
]

LEADERBOARD_COLS_SECONDARY = [
    "last_updated",
    "eval_suite",
    "dataset",
    "multi_eval_suite",
    "tb_resolution_rate",
    "tb_tasks_passed",
    "tb_tasks_total",
    "tb_mode",
    "judge_score_eval_2",
    "judge_score_eval_8",
    "judge_score_eval_9",
    "judge_score_eval_10",
    "executor_elapsed_sec",
    "judge_model",
    "judge_thinking_level",
    "judge_elapsed_sec",
    "judge_prompt_tokens",
    "judge_candidates_tokens",
    "judge_total_tokens",
    "executor_total_tokens",
    "map_n_chunks",
    "map_elapsed_sec",
    "reduce_model",
    "reduce_elapsed_sec",
    "reduce_total_tokens",
    "filter_compression_ratio",
    "filter_dropped_progress",
    "filter_priority_kept",
    "drain_n_clusters",
    "anomaly_n_windows",
    "pipeline_total_tokens",
    "config_temperature",
    "config_seed",
]

LEADERBOARD_COLS = [*LEADERBOARD_COLS_ESSENTIAL, *LEADERBOARD_COLS_SECONDARY]

REPORT_METRIC_KEYS = tuple(LEADERBOARD_COLS_ESSENTIAL)


@dataclass(frozen=True)
class ProjectConfig:
    primary_ranking_metric: str = PRIMARY_RANKING_METRIC
    score_highlight_threshold: int = SCORE_HIGHLIGHT_THRESHOLD
    judge_criteria: tuple[str, ...] = JUDGE_CRITERIA
    pipeline_phases: tuple[str, ...] = PIPELINE_PHASES
    default_baseline_experiment: str = DEFAULT_BASELINE_EXPERIMENT
    distill_phase_names: tuple[str, ...] = ("distill", "reduce")
    results_prefix: str = RESULTS_PREFIX


LOG_GUARD_CONFIG = ProjectConfig()
