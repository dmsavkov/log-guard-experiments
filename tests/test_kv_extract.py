"""Tier 3 — KV extraction (freq skip, colon paths, hash groups)."""

from log_guard.preprocess.value_extract_v18 import extract_values_v18


def _cfg(**overrides):
    base = {
        "extract_mode": "manual",
        "extract_kv": True,
        "extract_eq_kv": True,
        "extract_colon_kv": True,
        "extract_pip_heuristic": True,
        "min_hash_line_len": 0,
        "max_hash_groups": 10,
        "kv_freq_skip_threshold": 25,
        "short_hash": True,
        "pointer_format": "bracket",
    }
    base.update(overrides)
    return base


def test_equals_kv():
    lines = ["learning_rate=0.001"]
    out, stats = extract_values_v18(lines, _cfg())
    assert stats.records
    assert "learning_rate=0.001" not in out[0] or "[#" in out[0]


def test_colon_kv():
    lines = ["status: ok"]
    out, stats = extract_values_v18(lines, _cfg())
    assert stats.records
    assert any("status" in r.top_keys for r in stats.records)


def test_colon_kv_path():
    lines = ["code_input: /kaggle/input/dataset/train.csv"]
    out, stats = extract_values_v18(lines, _cfg())
    assert stats.records
    assert "train.csv" in stats.records[0].stored_value or "code_input" in stats.records[0].top_keys


def test_freq_skip_25():
    lines = [f"loss={i % 3}" for i in range(30)]
    lines = ["loss=0.5"] * 30
    out, stats = extract_values_v18(lines, _cfg(kv_freq_skip_threshold=25))
    kv_recs = [r for r in stats.records if r.kind == "kv"]
    assert len(kv_recs) == 0
    assert sum(1 for ln in out if ln and "loss=0.5" in ln) == 30


def test_freq_skip_under():
    lines = ["metric=1.0"] * 20
    out, stats = extract_values_v18(lines, _cfg(kv_freq_skip_threshold=25))
    assert stats.records


def test_freq_pair_not_key_alone():
    lines = [f"loss={i}" for i in range(25)]
    out, stats = extract_values_v18(lines, _cfg(kv_freq_skip_threshold=25))
    assert stats.records


def test_pip_install():
    lines = ["pip install torch==2.1.0 transformers"]
    out, stats = extract_values_v18(lines, _cfg())
    assert stats.records
    assert any("pip" in r.stored_value.lower() or "torch" in r.stored_value for r in stats.records)


def test_max_10_groups():
    lines = [f"key{i}=val{i}" for i in range(15)]
    out, stats = extract_values_v18(lines, _cfg(max_hash_groups=10, group_kv_buffer=5))
    group_recs = [r for r in stats.records if r.kind in ("group", "hash")]
    assert len(group_recs) <= 10


def test_min_hash_line_len_0():
    lines = ["a=1"]
    out, stats = extract_values_v18(lines, _cfg(min_hash_line_len=0))
    assert stats.records
