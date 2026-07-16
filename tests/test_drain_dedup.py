"""Tests for v0.13 drain deduplication."""

from log_guard.preprocess.drain_dedup import (
    build_drain_dedup_payload,
    build_drain_rle_timeline,
    merge_templates_jaccard,
)
from log_guard.preprocess.inline_drain import assign_line_clusters


def test_drain_rle_collapses_repeats():
    lines = [
        "Connection timeout on db",
        "Connection timeout on db",
        "Connection timeout on db",
        "pass_rate=0.5 result",
    ]
    payload, stats = build_drain_dedup_payload(lines, {}, temporal_stripped=False)
    assert stats.run_length_merged >= 2
    assert "[x3]" in payload
    assert stats.output_lines <= stats.input_lines


def test_frequent_only_no_x1_tax():
    lines = [
        "Server connection opened",
        "Different unique event",
        "repeat line here",
        "repeat line here",
    ]
    payload, _ = build_drain_dedup_payload(
        lines, {"frequent_only_rle": True}, temporal_stripped=False
    )
    assert "[x1]" not in payload
    assert "Server connection opened" in payload
    assert "[x2]" in payload


def test_frequent_only_raw_singles_in_timeline():
    lines = ["alpha", "beta", "gamma", "gamma"]
    cids, clusters = assign_line_clusters(lines, {"drain_sim_th": 0.2})
    timeline, merged, rle_blocks, raw_kept = build_drain_rle_timeline(
        lines, cids, clusters, frequent_only_rle=True
    )
    assert raw_kept >= 2
    assert rle_blocks == 1
    assert merged == 1
    assert any("gamma" in t for t in timeline) or "[x2]" in " ".join(timeline)


def test_template_jaccard_merge_unions_similar():
    clusters = {
        1: {"template": "Connection failed to <*>", "count": 10, "samples": []},
        2: {"template": "Connection dropped to <*>", "count": 5, "samples": []},
        3: {"template": "pass_rate=<*>", "count": 1, "samples": []},
    }
    remap, st = merge_templates_jaccard(clusters, threshold=0.5)
    assert st.merged_pairs >= 1
    assert remap[1] == remap[2] or remap[1] != remap[3]
