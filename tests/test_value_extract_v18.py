"""v0.18 value extraction tests."""

from log_guard.preprocess.value_extract_v18 import extract_values_v18
from log_guard.preprocess.value_paste import (
    build_block_payload,
    paste_block_heading_params,
    paste_minimal_keys,
    paste_line_anchor_block,
)


MULTILINE_DICT = """\
| __main__:main:51 - Resolved config for code05e_repair_min:
{
"format_version": "v1",
"seed": 42,
"backend": "code_opt",
"model_slug": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
"load_in_4bit": true,
"max_seq_length": 2048
}
"""


def test_multiline_dict_extracted():
    lines = MULTILINE_DICT.splitlines()
    out, stats = extract_values_v18(
        lines,
        {"extract_mode": "lark_exhaustive", "extract_dict": True, "min_hash_line_len": 0},
    )
    payload = "\n".join(out)
    assert '"seed": 42' not in payload
    assert "{\n" not in payload or "[HASH_" in payload or "[H#" in payload
    assert len(stats.records) >= 1
    assert any("format_version" in r.stored_value for r in stats.records)


def test_interrupted_json_island_from_10txt():
    from pathlib import Path
    from log_guard.log_prep import clean_log_content, strip_kaggle_header

    raw = Path("data/eval_1/raw/10.txt").read_text(encoding="utf-8")
    lines = [ln for ln in clean_log_content(strip_kaggle_header(raw)).splitlines() if ln.strip()]
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_list": True,
            "extract_kv": True,
            "extract_tensor": True,
            "extract_entropy": True,
            "min_hash_line_len": 0,
        },
    )
    payload = "\n".join(out)
    assert "mbpp_eval_ids" not in payload or "[HASH_" in payload
    assert any("mbpp_eval_ids" in r.stored_value for r in stats.records)


def test_group_buffer_merges_to_single_record():
    lines = ["a=1 b=2", "c=3 d=4", "e=5 f=6"] * 12
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "manual",
            "extract_kv": True,
            "group_kv_buffer": 30,
            "min_hash_line_len": 0,
            "short_hash": True,
        },
    )
    group_recs = [r for r in stats.records if r.kind == "group"]
    assert len(group_recs) == 2  # flush at 30 + trailing 6


def test_exhaustive_hash_stack_merges_by_key_count():
    lines = [f"param{i}=val{i}" for i in range(12)]
    lines = [lines[0], "plain log"] + lines[1:]  # interleaved non-hash line
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_kv": True,
            "group_hash_buffer": 10,
            "min_hash_line_len": 0,
        },
    )
    group_recs = [r for r in stats.records if r.kind == "group"]
    assert len(group_recs) >= 1
    ptr_lines = [ln for ln in out if ln.startswith("[HASH_") or ln.startswith("[H#")]
    assert len(ptr_lines) < len(lines) - 1  # merged fewer than individual hashes


def test_interleaved_hash_stack_merges_at_last_slot():
    from log_guard.preprocess.value_extract import ExtractedRecord
    from log_guard.preprocess.value_extract_v18 import (
        V18ExtractConfig,
        _apply_hash_stack_merge,
        _pointer_with_keys,
    )

    cfg = V18ExtractConfig()
    rec_a = ExtractedRecord(
        hash_id="AAAA0001",
        line_no=1,
        kind="dict",
        summary="a",
        stored_value='{"k1": 1, "k2": 2}',
        original_len=10,
        top_keys=["k1", "k2"],
    )
    rec_b = ExtractedRecord(
        hash_id="BBBB0002",
        line_no=3,
        kind="dict",
        summary="b",
        stored_value='{"k3": 3}',
        original_len=10,
        top_keys=["k3"],
    )
    rec_c = ExtractedRecord(
        hash_id="CCCC0003",
        line_no=5,
        kind="dict",
        summary="c",
        stored_value='{"k4": 4, "k5": 5}',
        original_len=10,
        top_keys=["k4", "k5"],
    )
    lines = [
        "log",
        _pointer_with_keys("AAAA0001", ["k1", "k2"], cfg),
        "log",
        _pointer_with_keys("BBBB0002", ["k3"], cfg),
        "log",
        _pointer_with_keys("CCCC0003", ["k4", "k5"], cfg),
    ]
    out, kept = _apply_hash_stack_merge(lines, [rec_a, rec_b, rec_c], 5, cfg)
    assert out == [
        "log",
        "log",
        "log",
        out[-1],
    ]
    assert out[-1].startswith("[HASH_")
    assert "k1" in out[-1] or "k5" in out[-1]
    assert len([r for r in kept if r.kind == "group"]) == 1
    assert "AAAA0001" not in {r.hash_id for r in kept}


def test_trailing_partial_stack_merged():
    lines = [f"k{i}=v{i}" for i in range(7)]
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_kv": True,
            "group_hash_buffer": 10,
            "min_hash_line_len": 0,
        },
    )
    group_recs = [r for r in stats.records if r.kind == "group"]
    assert len(group_recs) == 1
    assert len([ln for ln in out if ln.startswith("[HASH_")]) == 1


def test_block_header_only_keeps_inline_values():
    lines = ['{"seed": 42, "backend": "code_opt"}', "plain log line"]
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_block_header_only": True,
            "min_hash_line_len": 0,
        },
    )
    assert '"seed": 42' in out[0]
    assert len(stats.records) >= 1
    payload = build_block_payload(out, stats.records, block_size=10, include_pointers=True)
    assert "[HASH_" in payload.split("\n", 1)[1].split("\n", 1)[0]
    assert '"seed": 42' in payload


def test_ref_pointer_format():
    lines = ['{"a": 1, "b": 2}']
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "lark_exhaustive",
            "extract_dict": True,
            "pointer_format": "ref",
            "min_hash_line_len": 0,
        },
    )
    assert out[0].startswith("[Ref 1]")
    assert stats.records[0].hash_id == "1"


def test_block_payload_strips_inline_hashes():
    from log_guard.preprocess.value_extract import ExtractedRecord

    lines = ["[HASH_ABCD1234] seed, stratify", "plain line"]
    rec = ExtractedRecord(
        hash_id="ABCD1234",
        line_no=1,
        kind="dict",
        summary="d",
        stored_value="{}",
        original_len=1,
        top_keys=["seed"],
    )
    payload = build_block_payload(lines, [rec], block_size=10, include_pointers=True)
    assert payload.count("[HASH_ABCD1234]") == 1
    assert "[Block 1-2]" in payload
    assert "plain line" in payload
    assert "stratify" not in payload


def test_block_payload_no_pointers_when_disabled():
    from log_guard.preprocess.value_extract import ExtractedRecord

    lines = ["log line with config", "another line"]
    rec = ExtractedRecord(
        hash_id="ABCD1234",
        line_no=1,
        kind="dict",
        summary="d",
        stored_value='{"seed": 1}',
        original_len=1,
        top_keys=["seed"],
    )
    payload = build_block_payload(lines, [rec], block_size=10, include_pointers=False)
    header = payload.split("\n", 1)[0]
    assert header == "[Block 1-2]"


def test_minimal_keys_inline():
    from log_guard.preprocess.value_extract import ExtractedRecord

    rec = ExtractedRecord(
        hash_id="ABC",
        line_no=1,
        kind="kv",
        summary="kv",
        stored_value='{"x": 1}',
        original_len=10,
        top_keys=["x", "y", "z"],
    )
    out = paste_minimal_keys("saw [H#ABC] here", [rec])
    assert out == "saw [H#ABC] (x, y, z) here"


def test_line_anchor_block_injects():
    from log_guard.preprocess.value_extract import ExtractedRecord

    rec = ExtractedRecord(
        hash_id="ABCD1234",
        line_no=50,
        kind="dict",
        summary="d",
        stored_value="{}",
        original_len=1,
        top_keys=["seed"],
    )
    dist = "[Block 1-100] Model trained.\n[Block 101-200] Eval done."
    out = paste_line_anchor_block(dist, [rec])
    assert "[HASH_ABCD1234]" in out
    assert "seed" in out


def test_block_heading_params_appends():
    from log_guard.preprocess.value_extract import ExtractedRecord

    rec = ExtractedRecord(
        hash_id="ABC",
        line_no=50,
        kind="group",
        summary="group (3 hashes, 5 keys)",
        stored_value='{"seed": 1, "lr": 0.1, "epochs": 3, "batch": 8, "opt": "adam"}',
        original_len=1,
        top_keys=["seed", "lr", "epochs"],
    )
    dist = "### Block 1\nTraining started.\n\n### Block 2\nEval done."
    out = paste_block_heading_params(
        dist, [rec], block_size=100, total_lines=200, short_hash=True
    )
    assert "### Block 1" in out
    assert "Extracted Values:" in out
    assert "[H#ABC]" in out
    assert "seed" in out
    assert "### Block 2\nEval done." in out


def test_block_heading_params_fallback_block_range():
    from log_guard.preprocess.value_extract import ExtractedRecord

    rec = ExtractedRecord(
        hash_id="ABC",
        line_no=50,
        kind="group",
        summary="group",
        stored_value='{"seed": 1}',
        original_len=1,
        top_keys=["seed"],
    )
    dist = "[Block 1-100] Training started.\n[Block 101-200] Eval done."
    out = paste_block_heading_params(
        dist, [rec], block_size=100, total_lines=200, short_hash=True
    )
    assert "Extracted Values:" in out
    assert "[H#ABC]" in out
    assert "[Block 101-200] Eval done." in out


def test_bracket_pointer_format():
    lines = ['{"a": 1, "b": 2}']
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "lark_exhaustive",
            "extract_dict": True,
            "pointer_format": "bracket",
            "min_hash_line_len": 0,
        },
    )
    assert out[0].startswith("[#1]")
    assert stats.records[0].hash_id == "1"


def test_block_header_multiline_pointers():
    from log_guard.preprocess.value_extract import ExtractedRecord

    lines = ["log line"]
    rec = ExtractedRecord(
        hash_id="ABC",
        line_no=1,
        kind="dict",
        summary="d",
        stored_value="{}",
        original_len=1,
        top_keys=["seed"],
    )
    payload = build_block_payload(lines, [rec], block_size=10, include_pointers=True)
    assert "[Block 1-1]\n[H#ABC]" in payload
    assert "[H#ABC] seed" in payload.split("\n", 2)[1]


def test_line_remove_drops_hashed_lines():
    lines = ['{"seed": 42, "backend": "code_opt"}', "plain log line"]
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_line_remove": True,
            "min_hash_line_len": 0,
        },
    )
    assert len(out) == 1
    assert out[0] == "plain log line"
    assert len(stats.records) >= 1


def test_kv_keep_inline_only():
    lines = ["param1=val1 param2=val2", '{"seed": 42}']
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_kv": True,
            "extract_line_remove": True,
            "extract_kv_keep_inline": True,
            "min_hash_line_len": 0,
        },
    )
    assert "param1=val1" in out[0]
    assert len(out) == 1
    kv_recs = [r for r in stats.records if r.kind == "kv"]
    assert len(kv_recs) >= 1


def test_kernel_command_line_skips_kv():
    from log_guard.preprocess.value_extract_v18 import _manual_kv_pairs

    line = "Kernel command line: ro root=LABEL=/ rhgb quiet"
    assert _manual_kv_pairs(line) == []


def test_block_header_only_record_merge():
    lines = [f"param{i}=val{i}" for i in range(12)]
    out, stats = extract_values_v18(
        lines,
        {
            "extract_mode": "exhaustive_total",
            "extract_kv": True,
            "group_hash_buffer": 10,
            "extract_block_header_only": True,
            "min_hash_line_len": 0,
        },
    )
    group_recs = [r for r in stats.records if r.kind == "group"]
    assert len(group_recs) >= 1
    assert all("param" in ln for ln in out if ln.strip())
    assert not any(ln.startswith("[HASH_") or ln.startswith("[H#") for ln in out)
