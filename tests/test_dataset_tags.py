"""Tests for dataset tag resolution."""

from pathlib import Path

from log_guard.eval.dataset_tags import resolve_dataset_tags


def test_resolve_dataset_tags_multi_eval_parent():
    tags = resolve_dataset_tags(
        {"multi_eval_suite": "kaggle_ml", "eval_suite": ["2", "8", "9", "10"]}
    )
    assert tags["dataset"] == "kaggle_ml"
    assert tags["multi_eval_suite"] == "kaggle_ml"


def test_resolve_dataset_tags_subrun():
    tags = resolve_dataset_tags({"multi_eval_suite": "loghub_sample", "eval_id": "linux"})
    assert tags["dataset"] == "loghub_sample/linux"
    assert tags["eval_id"] == "linux"


def test_resolve_dataset_tags_infers_suite_from_eval_id():
    tags = resolve_dataset_tags({"eval_id": "10"})
    assert tags["dataset"] == "kaggle_ml/10"
    assert tags["multi_eval_suite"] == "kaggle_ml"


def test_resolve_dataset_tags_default_single_run():
    tags = resolve_dataset_tags(
        {"input_raw": str(Path("data/eval_1/raw/10.txt"))}
    )
    assert tags["dataset"] == "10"
