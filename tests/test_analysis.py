"""Unit tests for analysis/_lib pure helpers."""

from __future__ import annotations

from pathlib import Path

from analysis._lib.flatten import config_variance_keys, flatten_json, values_semantically_equal
from analysis._lib.metrics import leaderboard_row, log_input_chars
from analysis.leaderboard import build_leaderboard

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "test_results"
FIXTURE_RUN = FIXTURE_ROOT / "v0.2" / "baseline_filtered" / "20260628T210529Z"


def test_flatten_json_sorted_keys():
    flat = flatten_json({"b": 1, "a": {"z": 2, "y": 3}})
    assert flat == {"a.y": 3, "a.z": 2, "b": 1}


def test_values_semantically_equal_dict_order():
    assert values_semantically_equal({"a": 1, "b": 2}, {"b": 2, "a": 1})


def test_config_variance_keys():
    keys = config_variance_keys([{"model": "a", "seed": 1}, {"model": "b", "seed": 1}])
    assert keys == ["model"]


def test_log_input_chars_from_filtered_file():
    chars = log_input_chars(FIXTURE_RUN, {})
    assert chars == len("filtered log placeholder for char count test\n")


def test_leaderboard_row_scores_and_tokens():
    metrics = {
        "phases": {
            "filter": {"input_lines": 100, "output_lines": 50},
            "distill": {
                "model": "gemini-3.1-flash-lite",
                "backend": "google",
                "elapsed_ms": 1000,
                "output_chars": 500,
                "tokens": {"total_tokens": 500, "prompt_tokens": 400, "candidates_tokens": 100},
            },
            "judge": {
                "model": "gemma-4-31b-it",
                "elapsed_ms": 2000,
                "tokens": {"total_tokens": 300},
                "overall_score": 12,
                "verdict": "Good",
                "criteria": {
                    "time_to_read": {"score": 3},
                    "concision": {"score": 2},
                    "faithfulness": {"score": 3},
                    "error_coverage": {"score": 2},
                    "completeness": {"score": 2},
                },
            },
        }
    }
    row = leaderboard_row(
        topic="v0.2",
        experiment="test",
        run_timestamp="2026-01-01",
        run_dir="v0.2/test/ts",
        run_dir_path=FIXTURE_RUN,
        config={"preliminary": False},
        metrics=metrics,
    )
    assert row["judge_overall_score"] == 12
    assert row["executor_input_tokens"] == 400
    assert row["pipeline_elapsed_sec"] == 1.0  # distill only; judge excluded
    assert row["judge_elapsed_sec"] == 2.0
    assert row["log_input_chars"] is not None
    assert row["distilled_chars"] == 500
    assert not row["run_dir"].startswith("results/")


def test_build_leaderboard_fixture():
    df = build_leaderboard(FIXTURE_ROOT)
    assert len(df) == 2
    assert df.iloc[0]["judge_overall_score"] == 15
    assert df.iloc[0]["experiment"] == "baseline_filtered"
    assert df.iloc[0]["topic"] == "v0.2"


def test_score_below_threshold():
    row = leaderboard_row(
        topic="v0.2",
        experiment="bad",
        run_timestamp="t",
        run_dir="v0.2/bad/ts",
        run_dir_path=None,
        config={},
        metrics={"phases": {"judge": {"overall_score": 5, "criteria": {}}}},
    )
    assert row["score_above_threshold"] is False
