"""Tier 4 — ghost / drain RLE behavior."""

from log_guard.preprocess.drain_dedup import build_drain_rle_timeline
from log_guard.preprocess.ghost_projection import build_ghost_projection_payload
from log_guard.preprocess.inline_drain import assign_line_clusters_with_miner


def _cfg():
    return {
        "drain_sim_th": 0.5,
        "drain_depth": 4,
        "drain_extended_masks": True,
        "frequent_only_rle": True,
        "sequence_collapse": False,
        "ghost_cluster_strip": False,
    }


def test_no_x1_emission():
    lines = ["unique line alpha", "unique line beta"]
    cids, clusters, _ = assign_line_clusters_with_miner(lines, _cfg())
    timeline, _, _, _ = build_drain_rle_timeline(
        lines, cids, clusters, frequent_only_rle=True
    )
    assert not any(ln.startswith("[×1]") for ln in timeline)


def test_duplicate_collapse():
    lines = ["ERR timeout host=1"] * 4
    cids, clusters, _ = assign_line_clusters_with_miner(lines, _cfg())
    timeline, merged, _, _ = build_drain_rle_timeline(
        lines, cids, clusters, frequent_only_rle=True
    )
    assert merged >= 2
    assert any(ln.startswith("[×") for ln in timeline)


def test_sequence_collapse():
    lines = ["A event", "B event", "A event", "B event", "A event", "B event"]
    payload, stats, _ = build_ghost_projection_payload(
        lines,
        {**_cfg(), "sequence_collapse": True, "sequence_max_pattern_len": 2},
    )
    assert stats.sequence_collapse is not None
    assert "[×" in payload or "A event" in payload


def test_drain_preserves_tags():
    lines = ["[#3] template line", "[#3] template line"]
    payload, _, _ = build_ghost_projection_payload(
        lines,
        {**_cfg(), "lexical_strip_punct": False, "lexical_remove_numbers": False},
    )
    assert "[#3]" in payload


def test_drain_sim_05():
    lines = [f"Connection from 10.0.0.{i % 3} port {80 + i % 2}" for i in range(8)]
    payload, stats, _ = build_ghost_projection_payload(lines, {**_cfg(), "drain_sim_th": 0.5})
    assert stats.templates_used >= 1


def test_zero_compression():
    lines = ["only one unique line here"]
    payload, stats, _ = build_ghost_projection_payload(lines, _cfg())
    assert "only one unique line here" in payload
    assert stats.output_lines >= 1
