"""Multi-eval subrun session paths stay under results/multi_eval/."""

from __future__ import annotations

from pathlib import Path

from log_guard.eval.multi_eval import run_multi_eval_suite
from log_guard.experiments.baseline_gemini import run_baseline_gemini
from log_guard.experiments.common import _build_config
from log_guard.session import ExperimentSession, RESULTS_ROOT


def test_session_run_dir_nested_under_multi_eval(tmp_path, monkeypatch):
    monkeypatch.setattr("log_guard.session.RESULTS_ROOT", tmp_path)
    monkeypatch.setattr("log_guard.eval.multi_eval.RESULTS_ROOT", tmp_path)
    eval_dir = tmp_path / "multi_eval" / "suite" / "exp" / "ts" / "intermediate" / "eval_10"
    session = ExperimentSession(
        "baseline_gemini",
        _build_config(
            "baseline_gemini",
            {
                "topic": "multi_eval/suite",
                "session_run_dir": str(eval_dir),
                "multi_eval_subrun": True,
                "eval_id": "10",
            },
            preliminary=False,
        ),
    )
    assert session.run_dir == eval_dir
    assert session.run_dir.is_dir()
    assert "multi_eval" in session.run_dir.parts
    assert session.run_dir.parts[-2:] == ("intermediate", "eval_10")


def test_multi_eval_subrun_does_not_create_topic_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("log_guard.session.RESULTS_ROOT", tmp_path)
    monkeypatch.setattr("log_guard.eval.multi_eval.RESULTS_ROOT", tmp_path)

    def _dry_runner(exp_cfg, *, preliminary=False, dry_run=False):
        return run_baseline_gemini(exp_cfg, preliminary=preliminary, dry_run=True)

    parent = run_multi_eval_suite(
        "baseline_gemini",
        _dry_runner,
        {"model": "gemini-3.1-flash-lite", "eval_suite": ["10"]},
        suite_name="super_multi_eval_smoke",
        dry_run=True,
    )
    assert parent.run_dir.is_relative_to(tmp_path / "multi_eval" / "super_multi_eval_smoke")
    eval_dir = parent.intermediate_dir / "eval_10"
    assert eval_dir.is_dir()
    assert (eval_dir / "metrics.json").is_file()
    assert not (tmp_path / "v0.1").exists()
    assert not (tmp_path / "v0.2").exists()
