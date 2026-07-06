"""Eval path resolution and gold wiring."""

from log_guard.experiments.common import _build_config, resolve_eval_paths
from log_guard.session import DATA_GOLD, DATA_RAW


def test_resolve_eval_paths_uses_eval_id():
    raw, gold = resolve_eval_paths({"eval_id": "linux"})
    assert raw.name == "linux.txt"
    assert gold.name == "linux.txt"


def test_build_config_sets_gold_for_linux_probe():
    cfg = _build_config(
        "values_v18_control",
        {"eval_id": "linux", "topic": "v0.18"},
        preliminary=False,
    )
    assert cfg["input_raw"].endswith("linux.txt")
    assert cfg["input_gold"].endswith("linux.txt")
    assert cfg["input_gold"] != str(DATA_GOLD)
    assert cfg["input_raw"] != str(DATA_RAW)
