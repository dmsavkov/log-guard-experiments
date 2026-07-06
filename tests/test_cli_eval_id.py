"""CLI --eval-id routes runs to topic/exp_id/eval_id/timestamp."""

from __future__ import annotations

from log_guard.experiments.baseline_gemini import run_baseline_gemini
from log_guard.experiments.common import _build_config
from log_guard.session import ExperimentSession


def test_session_path_includes_eval_id(tmp_path, monkeypatch):
    monkeypatch.setattr("log_guard.session.RESULTS_ROOT", tmp_path)
    session = ExperimentSession(
        "values_v18_exhaustive_anchor_merge_nokv",
        _build_config(
            "values_v18_exhaustive_anchor_merge_nokv",
            {"eval_id": "linux", "topic": "v0.18"},
            preliminary=False,
        ),
    )
    assert session.run_dir.parts[-3:-1] == (
        "values_v18_exhaustive_anchor_merge_nokv",
        "linux",
    )
    assert "10" not in session.run_dir.parts


def test_run_with_eval_id_uses_linux_raw(tmp_path, monkeypatch):
    monkeypatch.setattr("log_guard.session.RESULTS_ROOT", tmp_path)
    cfg = {
        **{"model": "gemini-3.1-flash-lite", "topic": "v0.18"},
        "eval_id": "linux",
        "skip_judge": True,
    }
    session = run_baseline_gemini(cfg, dry_run=True)
    assert session.config["input_raw"].endswith("linux.txt")
    assert "linux" in session.run_dir.parts
