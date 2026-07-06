"""Drain slug masks via native MaskingInstruction (not extra_mask — drain3 has no such API)."""

from drain3.masking import LogMasker

from log_guard.preprocess.drain_config import _SLUG_MASKS
from log_guard.preprocess.inline_drain import assign_line_clusters
from log_guard.preprocess.pipe_config import (
    GHOST_ONLY_MIN_CHARS,
    SUMMARIZE_MIN_CHARS,
    PipeRoute,
    route_after_soft_clean,
)


def test_route_after_soft_clean_thresholds():
    assert route_after_soft_clean(GHOST_ONLY_MIN_CHARS - 1) is PipeRoute.STOP
    assert route_after_soft_clean(GHOST_ONLY_MIN_CHARS) is PipeRoute.GHOST_ONLY
    assert route_after_soft_clean(SUMMARIZE_MIN_CHARS - 1) is PipeRoute.GHOST_ONLY
    assert route_after_soft_clean(SUMMARIZE_MIN_CHARS) is PipeRoute.FULL


def test_slug_masks_applied_by_log_masker():
    masker = LogMasker(_SLUG_MASKS, "<:", ":>")
    assert masker.mask("Available params: [#1]") == "Available params: <:SLUG:>"
    assert masker.mask("Error at [T42] during batch") == "Error at <:TRACE:> during batch"


def test_drain_slug_masks_cluster_when_extended_masks_off():
    """Slug masks merge [#N] lines; Drain also parametrize_numeric_tokens without extended masks."""
    lines = [
        "Available params: [#1]",
        "Available params: [#2]",
        "Available params: [#3]",
    ]
    cfg = {"drain_sim_th": 0.5, "drain_depth": 4, "drain_extended_masks": False, "drain_slug_masks": True}
    cids, clusters = assign_line_clusters(lines, cfg)
    assert len({c for c in cids if c >= 0}) == 1
    assert len(clusters) == 1
    tpl = next(iter(clusters.values()))["template"]
    assert "SLUG" in tpl or "<:*:" in tpl


def test_ghost_projection_collapses_slugged_lines():
    from log_guard.preprocess.ghost_projection import build_ghost_projection_payload

    lines = ["Available params: [#1]", "Available params: [#2]"]
    payload, stats, _ = build_ghost_projection_payload(
        lines,
        {
            "drain_sim_th": 0.5,
            "drain_depth": 4,
            "drain_slug_masks": True,
            "drain_extended_masks": False,
            "sequence_collapse": False,
        },
    )
    assert stats.templates_used == 1
    assert stats.run_length_merged >= 1
    assert "<DRAIN:" not in payload
    assert "Ghost projection" not in payload
