"""Tests for Drain parameter → [#N] registry merge (Phase 5)."""

from log_guard.preprocess.drain_kv_merge import (
    collect_drain_kv_records,
    merge_drain_records,
    pointerize_rle_timeline,
)
from log_guard.preprocess.inline_drain import assign_line_clusters_with_miner
from log_guard.preprocess.ghost_projection import build_ghost_projection_payload
from log_guard.preprocess.value_extract import ExtractedRecord


def _drain_cfg() -> dict:
    return {
        "drain_sim_th": 0.2,
        "drain_depth": 4,
        "drain_extended_masks": True,
        "drain_extra_delimiters": [],
    }


def test_collect_drain_kv_records_registers_synthetic_keys():
    lines = [
        "Connection from 10.0.0.1 port 8080",
        "Connection from 10.0.0.2 port 8081",
        "Connection from 10.0.0.1 port 8080",
    ]
    cids, clusters, miner = assign_line_clusters_with_miner(lines, _drain_cfg())
    records, stored_to_hid, _ = collect_drain_kv_records(
        miner, lines, cids, clusters, source_lines=lines, short_hash=True, pointer_format="bracket"
    )
    assert records
    assert any(r.kind == "drain" for r in records)
    assert any("ip" in r.top_keys or "8080" in r.stored_value for r in records)
    assert stored_to_hid


def test_pointerize_rle_timeline_replaces_drain_masks():
    lines = [
        "Connection from 10.0.0.1 port 8080",
        "Connection from 10.0.0.1 port 8080",
        "Connection from 10.0.0.1 port 8080",
    ]
    cfg = _drain_cfg()
    cids, clusters, miner = assign_line_clusters_with_miner(lines, cfg)
    records, stored_to_hid, cid_to_hid = collect_drain_kv_records(
        miner, lines, cids, clusters, source_lines=lines, short_hash=True
    )
    tpl = clusters[cids[0]]["template"]
    timeline = [f"[x3] {tpl}"]
    out = pointerize_rle_timeline(
        timeline,
        miner=miner,
        masked_lines=lines,
        cids=cids,
        clusters=clusters,
        stored_to_hid=stored_to_hid,
        cid_to_hid=cid_to_hid,
        source_lines=lines,
        pointer_format="bracket",
        short_hash=True,
    )
    assert out[0].startswith("[x3]")
    assert "[#" in out[0]
    assert "<:" not in out[0]


def test_ghost_projection_drain_kv_merge_enabled():
    lines = [
        "Connection from alpha host port http",
        "Connection from alpha host port http",
        "Connection from beta host port https",
        "Connection from alpha host port http",
    ]
    payload, stats, drain_records = build_ghost_projection_payload(
        lines,
        {
            **_drain_cfg(),
            "drain_kv_merge": True,
            "short_hash": True,
            "pointer_format": "bracket",
            "sequence_collapse": False,
        },
    )
    assert stats.templates_used >= 1
    # Ghost digit-strip may leave no Drain <:MASK:> variance; merge path covered in test_collect_*.
    assert "<DRAIN:" not in payload


def test_merge_drain_records_dedups_hash_ids():
    lark = [
        ExtractedRecord(
            hash_id="1",
            line_no=1,
            kind="kv",
            summary="",
            stored_value="{}",
            original_len=2,
            top_keys=["a"],
        )
    ]
    drain = [
        ExtractedRecord(
            hash_id="2",
            line_no=2,
            kind="drain",
            summary="",
            stored_value='{"val_0": "8080"}',
            original_len=10,
            top_keys=["val_0"],
        ),
        ExtractedRecord(
            hash_id="1",
            line_no=3,
            kind="drain",
            summary="",
            stored_value="{}",
            original_len=2,
            top_keys=[],
        ),
    ]
    merged = merge_drain_records(lark, drain)
    assert len(merged) == 2
    assert {r.kind for r in merged} == {"kv", "drain"}
