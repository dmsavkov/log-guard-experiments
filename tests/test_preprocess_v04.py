"""Tests for v0.4 preprocess modules."""

from log_guard.preprocess.dedup import global_dedup_lines, sliding_dedup_lines
from log_guard.preprocess.dedup_counts import global_dedup_count_lines
from log_guard.preprocess.temporal_strip import temporal_strip_lines
from log_guard.preprocess.traceback_preserve import preserve_traceback_blocks
from log_guard.preprocess.masking import mask_line, shannon_entropy
from log_guard.preprocess.path_prune import prune_line
from log_guard.preprocess.rle import encode_rle
from log_guard.preprocess.traceback_graph import compact_tracebacks
from log_guard.preprocess.vocab import rle_block
from log_guard.preprocess.facts_extract import extract_facts
from log_guard.preprocess.word_vocab import encode_word_vocab
from log_guard.preprocess.warn_err import extract_warn_err


def test_shannon_entropy_low_for_text():
    assert shannon_entropy("hello world hello") < 5.0


def test_shannon_entropy_high_for_random():
    blob = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6"
    assert shannon_entropy(blob) > 4.5


def test_mask_tensor():
    line = "error: tensor((64, 3), dtype=float32) failed"
    out, stats = mask_line(line)
    assert "TENSOR" in out
    assert stats["tensors_replaced"] >= 1


def test_path_prune_site_packages():
    line = "/usr/local/lib/python3.12/dist-packages/torch/nn/functional.py:111 warn"
    out, changed = prune_line(line)
    assert changed
    assert ".../functional.py" in out


def test_sliding_dedup_drops_similar():
    lines = [
        "Unsloth: WARNING trust_remote_code is True.",
        "Unsloth: WARNING trust_remote_code is True!",
        "pass_rate=0.310 important",
    ]
    out, stats = sliding_dedup_lines(lines, threshold=0.7)
    assert stats.dropped >= 1
    assert any("pass_rate" in ln for ln in out)


def test_rle_collapses_repeats():
    lines = ["epoch 1 loss 2.0"] * 5 + ["pass_rate=0.5 result"]
    out, stats, _ = encode_rle(lines, exp_cfg={})
    assert stats.rle_blocks >= 1
    assert any("pass_rate" in ln for ln in out)
    assert stats.output_lines < len(lines)


def test_traceback_compaction():
    lines = [
        "Traceback (most recent call last):",
        '  File "main.py", line 10, in main',
        '  File "train.py", line 5, in train',
        "RuntimeError: CUDA OOM",
        "next log line",
    ]
    out, stats = compact_tracebacks(lines)
    assert stats.blocks_compacted == 1
    assert any("TRACE" in ln for ln in out)
    assert "next log line" in out


def test_vocab_rle_block():
    s = rle_block(cluster_id=42, count=100, template="Epoch <*>", first="2.0", last="0.1")
    assert "id=42" in s
    assert "count=100" in s


def test_warn_err_dedup_after_signature():
    ts1 = "2026-06-26 07:36:03.086 | INFO | dpo_rag.data:load:101 - Loaded 427 MBPP sanitized rows"
    ts2 = "2026-06-26 09:39:58.059 | INFO | dpo_rag.data:load:101 - Loaded 427 MBPP sanitized rows"
    out, stats = extract_warn_err([ts1, ts2], normalize_signatures=True)
    assert stats.duplicates_dropped >= 1
    assert len(out) == 1


def test_warn_err_phase_description_not_classified_as_fault():
    line = (
        "2026-06-26 09:39:54.548 | INFO | __main__:main:51 - "
        "Phase 5 Track C: greedy + 1 standard repair (task prompt + traceback tail)."
    )
    out, _ = extract_warn_err([line], normalize_signatures=True)
    assert len(out) == 1
    assert not out[0].startswith("ERR ")


def test_global_dedup_keeps_distinct_pass_rates():
    lines = [
        "Code eval pass_rate=0.260 pre_syntax=0 post_syntax=0",
        "Code eval pass_rate=0.310 pre_syntax=4 post_syntax=4",
        "Loaded 427 MBPP sanitized rows",
        "Loaded 427 MBPP sanitized rows",
    ]
    out, stats = global_dedup_lines(lines, threshold=0.85)
    assert stats.dropped >= 1
    assert any("0.260" in ln for ln in out)
    assert any("0.310" in ln for ln in out)


def test_facts_extract_binds_experiment_and_predictions():
    lines = [
        "=== scripts/run.py code05e_parallel3 --preliminary ===",
        'Resolved config for code05e_parallel3:',
        '"preliminary": true',
        "Code eval pass_rate=0.500 pre_syntax=0 post_syntax=0",
        "Saved 10 predictions -> predictions_post.json",
        "=== scripts/run.py code05e_repair_std ===",
        "Code eval pass_rate=0.310 pre_syntax=4 post_syntax=4",
        "Saved 300 predictions -> predictions_post.json",
    ]
    facts = extract_facts(lines)
    assert len(facts.metrics) == 2
    assert facts.metrics[0].experiment == "code05e_parallel3"
    assert facts.metrics[0].pass_rate == "0.500"
    assert facts.metrics[0].n_predictions == "10"
    assert facts.metrics[0].preliminary == "true"
    assert facts.metrics[1].experiment == "code05e_repair_std"
    assert facts.metrics[1].pass_rate == "0.310"


def test_word_vocab_encodes_frequent_tokens():
    text = "predictions predictions sanitized sanitized sanitized checkpoint checkpoint checkpoint checkpoint"
    out, stats = encode_word_vocab(text, top_n=2, min_len=7)
    assert stats.encoded_tokens >= 1
    assert out.startswith("VOCAB")


def test_temporal_strip_syslog():
    line = "Jun  9 06:06:20 combo sshd[12345]: Failed password for root"
    out, stats = temporal_strip_lines([line])
    assert stats.changed_lines == 1
    assert "Jun" not in out[0]
    assert "Failed password" in out[0]


def test_dedup_counts_aggregates():
    lines = ["kernel: usb disconnect", "kernel: usb disconnect", "pass_rate=0.5"]
    out, stats = global_dedup_count_lines(lines, threshold=0.85)
    assert stats.collapsed == 1
    assert any("(×2)" in ln for ln in out)
    assert any("pass_rate" in ln for ln in out)


def test_traceback_preserve_keeps_block():
    lines = [
        "Traceback (most recent call last):",
        '  File "main.py", line 10, in main',
        "RuntimeError: CUDA OOM",
        "next log line",
    ]
    out, stats = preserve_traceback_blocks(lines)
    assert stats.blocks_preserved == 1
    assert "[TRACEBACK]" in out
    assert "RuntimeError: CUDA OOM" in "\n".join(out)
    assert "next log line" in out
