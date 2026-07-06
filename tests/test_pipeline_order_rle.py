"""Pipeline order: Lark extract before inplace sanitize; RLE before sequence collapse."""

from __future__ import annotations

from pathlib import Path

from experiments.registry import EXPERIMENTS
from log_guard.experiments.compression_v023 import run_compression_v023
from log_guard.preprocess.drain_dedup import collapse_consecutive_cid_patterns
from log_guard.preprocess.inline_drain import assign_line_clusters_with_miner
from log_guard.preprocess.inplace_sanitize import sanitize_lines_inplace
from log_guard.preprocess.value_extract_v18 import extract_values_v18


def test_lark_extract_before_inplace_preserves_json_hashing():
    json_block = (
        '{"seed": 42, "stratify": "mbpp_length_quartile_sanitized", '
        '"mbpp_eval_ids": [6, 8, 16, 18, 22, 24, 30, 32]}'
    )
    lines = ["header line", json_block, "trailer line"]
    exp_cfg = EXPERIMENTS["v23_full_pipe_baseline_v3"]

    extracted, stats = extract_values_v18(lines, exp_cfg)
    assert stats.lines_hashed >= 1
    assert len(stats.records) >= 1
    joined = "\n".join(extracted)
    assert '"mbpp_eval_ids"' not in joined
    assert "6," not in joined.splitlines() or len(joined.splitlines()) <= 2

    sanitized, _ = sanitize_lines_inplace(lines)
    broken, broken_stats = extract_values_v18(sanitized, exp_cfg)
    assert broken_stats.lines_hashed <= stats.lines_hashed
    broken_joined = "\n".join(broken)
    assert broken_joined.count("\n") >= joined.count("\n") or broken_stats.lines_hashed < stats.lines_hashed


def test_eight_identical_lines_use_single_line_rle_not_sequence():
    line = "authentication failure; logname= uid=0 euid=0 tty=NODEVssh"
    lines = [line] * 8
    cfg = {"drain_sim_th": 0.5, "drain_depth": 4, "drain_extended_masks": True}
    cids, clusters, _ = assign_line_clusters_with_miner(lines, cfg)
    timeline, stats = collapse_consecutive_cid_patterns(lines, cids, clusters, max_pattern_len=4)
    assert len(timeline) == 1
    assert timeline[0].startswith("[×8]")
    assert "Sequence:" not in timeline[0]
    assert stats.patterns_collapsed == 1


def test_ab_pattern_uses_sequence_not_single_rle():
    a = "connection from 10.0.0.1"
    b = "check pass; user unknown"
    lines = [a, b, a, b, a, b]
    cfg = {"drain_sim_th": 0.3, "drain_depth": 4, "drain_extended_masks": True}
    cids, clusters, _ = assign_line_clusters_with_miner(lines, cfg)
    timeline, stats = collapse_consecutive_cid_patterns(lines, cids, clusters, max_pattern_len=4)
    joined = "\n".join(timeline)
    assert "Sequence:" in joined
    assert stats.patterns_collapsed >= 1


def test_v23_dataset10_payload_line_count_bounded():
    cfg = {**EXPERIMENTS["v23_full_pipe_baseline_v3"], "eval_id": "10"}
    session = run_compression_v023(
        "v23_full_pipe_baseline_v3", cfg, preliminary=False, dry_run=True
    )
    payload_path = Path(session.run_dir) / "intermediate" / "07_compressed_payload.txt"
    payload_lines = payload_path.read_text(encoding="utf-8").splitlines()
    orphan_json_lines = [
        ln
        for ln in payload_lines
        if ln.strip().rstrip(",").isdigit()
    ]
    assert len(payload_lines) < 200, f"payload too long: {len(payload_lines)} lines"
    assert len(orphan_json_lines) < 5, f"orphan JSON number lines: {orphan_json_lines[:10]}"


def test_v23_phase_order_extract_before_sanitize():
    cfg = {**EXPERIMENTS["v23_full_pipe_baseline_v3"], "eval_id": "10"}
    session = run_compression_v023(
        "v23_full_pipe_baseline_v3", cfg, preliminary=False, dry_run=True
    )
    inter = Path(session.run_dir) / "intermediate"
    assert (inter / "04_value_extract.txt").exists()
    assert (inter / "03b_inplace_sanitize.txt").exists()
    assert (inter / "03b_inplace_sanitize.txt").stat().st_mtime >= (
        inter / "04_value_extract.txt"
    ).stat().st_mtime
