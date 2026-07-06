"""Tier 1 — golden snapshot byte-diff (dry-run, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.golden_harness import GOLDEN_DIR, golden_path, read_artifact, run_pipeline_dry

GOLDEN_CASES = [
    ("10", "10_ghost_timeline.txt", False),
    ("linux", "linux_ghost_timeline.txt", False),
    ("cicd_docker_pytest_synth", "cicd_ghost_timeline.txt", False),
    ("aws_security_synth", "aws_ghost_timeline.txt", True),
    ("tiny_trace_synth", "tiny_trace_payload.txt", True),
]


def _assert_or_update(golden: Path, actual: str, golden_update: bool) -> None:
    if golden_update:
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(actual, encoding="utf-8")
        return
    if not golden.is_file():
        pytest.fail(f"Missing golden {golden}; run pytest --golden-update")
    expected = golden.read_text(encoding="utf-8")
    if actual != expected:
        pytest.fail(
            f"Golden mismatch for {golden.name}: "
            f"expected {len(expected)} bytes, got {len(actual)} bytes"
        )


@pytest.mark.parametrize("eval_id,golden_name,use_payload", GOLDEN_CASES)
def test_golden_ghost_timeline(eval_id: str, golden_name: str, use_payload: bool, golden_update: bool):
    run_dir = run_pipeline_dry(eval_id, force_ghost=use_payload)
    artifact = "07_compressed_payload.txt" if use_payload else "06_ghost_timeline.txt"
    actual = read_artifact(run_dir, artifact)
    assert actual.strip(), f"Empty artifact {artifact} for {eval_id}"
    _assert_or_update(golden_path(golden_name), actual, golden_update)


def test_golden_dir_exists():
    assert GOLDEN_DIR.name == "golden"
