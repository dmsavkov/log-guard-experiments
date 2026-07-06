"""Multi-eval suite definitions and path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

EVAL_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "eval_1"

# Kaggle ML experiment logs (gold summaries available).
KAGGLE_ML_SUITE = ["2", "8", "9", "10"]

# LogHub-style structured system logs (gold summaries in data/eval_1/gold/).
LOGHUB_SAMPLE_SUITE = ["apache", "linux", "healthapp", "zookeeper", "proxifier"]

HEADROOM_PROBE_SUITE = ["10", "linux"]
WHISPERER_LINUX_SUITE = ["linux"]

SUPER_MULTI_EVAL_SUITE = [
    "2",
    "8",
    "9",
    "10",
    "cursor_terminal",
    "linux",
    "pandas_aws_bench_reduced",
    "rasahq_bench_failed",
    "cicd_docker_pytest_synth",
    "docker_merge_failed",
]

# Small smoke subset (all have gold) for validating multi-eval wiring.
SUPER_MULTI_EVAL_SMOKE_SUITE = ["10", "cursor_terminal", "docker_merge_failed"]

MULTI_EVAL_SUITES: dict[str, dict[str, Any]] = {
    "kaggle_ml": {
        "description": "Kaggle ML experiment runner logs with human gold summaries",
        "eval_ids": KAGGLE_ML_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
    "loghub_sample": {
        "description": "LogHub structured logs (Apache, Linux, HealthApp, Zookeeper, Proxifier)",
        "eval_ids": LOGHUB_SAMPLE_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
    "headroom_probe": {
        "description": "Headroom LogCompressor vs baseline Gemini on Kaggle 10 + LogHub linux",
        "eval_ids": HEADROOM_PROBE_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
    "whisperer_linux": {
        "description": "LogWhisperer-style distill on LogHub linux.txt",
        "eval_ids": WHISPERER_LINUX_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
    "super_multi_eval": {
        "description": "Cross-domain: 4 Kaggle + CI/terminal failures + linux",
        "eval_ids": SUPER_MULTI_EVAL_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
    "super_multi_eval_smoke": {
        "description": "Smoke: kaggle 10 + cursor_terminal + docker_merge_failed",
        "eval_ids": SUPER_MULTI_EVAL_SMOKE_SUITE,
        "require_gold": True,
        "skip_judge": False,
    },
}

# Back-compat alias used by earlier CLI batch.
MULTI_EVAL_SUITE = KAGGLE_ML_SUITE

MULTI_EVAL_EXPERIMENT_IDS = [
    "baseline_filtered",
    "baseline_gemini",
    "facts_funnel_concise",
    "funnel_warnerr_drain",
    "warn_err_plus_drain_top15",
    "headroom_payload_facts",
    "drain_filtered_masks",
    "mask_rle_gemini",
    "drain_filtered_lowsim",
    "warn_err_only_gemini",
    "compact_prompt_gemini",
    "facts_funnel_no_drain",
]

# Headroom + whisperer probe experiment lists.
HEADROOM_PROBE_EXPERIMENT_IDS = [
    "baseline_gemini",
    "headroom_log_baseline_gemini",
]
WHISPERER_LINUX_EXPERIMENT_IDS = ["logwhisperer_phi_distill"]

# v0.12 isolated delta experiments (run via all_v0.12 / all_multi_eval_v012).
V12_MULTI_EVAL_EXPERIMENT_IDS = [
    "v012_control",
    "v012_chrono_prompt",
    "v012_chrono_dedup_counts",
    "v012_chrono_inline_drain",
    "v012_traceback_preserve",
    "v012_chrono_full",
]

# Diverse high-quality pipelines for cross-domain LogHub probe.
LOGHUB_MULTI_EVAL_EXPERIMENT_IDS = [
    "baseline_filtered",
    "facts_funnel_concise",
    "headroom_payload_facts",
    "mask_rle_gemini",
    "funnel_warnerr_drain",
    "warn_err_only_gemini",
    "drain_filtered_masks",
]

SUPER_MULTI_EVAL_EXPERIMENT_IDS = [
    "baseline_gemini",
    "output_v20_control",
    "drain_v17_ghost_projection",
    "chars_v16_special_extra",
    "values_v18_group_kv_close",
    "values_v18_exhaustive_line_anchor",
    "output_v20_stream_noun",
    "values_v18_exhaustive_anchor_merge_redacted",
    "values_v18_exhaustive_total_brackets_noun",
]


def multi_eval_topic(suite_name: str) -> str:
    """Results path: results/multi_eval/{suite_name}/{experiment}/{timestamp}."""
    return f"multi_eval/{suite_name}"


def eval_paths(eval_id: str, *, data_root: Path | None = None) -> tuple[Path, Path]:
    root = data_root or EVAL_DATA_ROOT
    return root / "raw" / f"{eval_id}.txt", root / "gold" / f"{eval_id}.txt"


def suite_experiment_ids(suite_name: str) -> list[str]:
    if suite_name == "loghub_sample":
        return list(LOGHUB_MULTI_EVAL_EXPERIMENT_IDS)
    return list(MULTI_EVAL_EXPERIMENT_IDS)
