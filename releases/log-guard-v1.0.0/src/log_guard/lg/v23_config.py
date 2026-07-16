"""Single source of truth for v23_full_pipe_baseline_v3 pipeline configuration."""

from __future__ import annotations

from log_guard.genai import DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_THINKING_LEVEL
from log_guard.preprocess.chars_v22_config import CharsV22Config, baseline_v2_exp_cfg

DEFAULT_DISTILL_MODEL = "gemini-3.1-flash-lite"


def build_v23_base_cfg() -> dict:
    """Shared v0.23 experiment base (_base in registry _v23_experiments)."""
    return {
        "judge_model": DEFAULT_JUDGE_MODEL,
        "judge_thinking_level": DEFAULT_JUDGE_THINKING_LEVEL,
        "topic": "v0.23",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "prompt_key": "stream_noun",
        "length_route_v23": True,
        **CharsV22Config.baseline().to_exp_cfg(),
        "stacktrace_mode": "schema_det_telegraphic",
        "stacktrace_extended_patterns": True,
        "preserve_trace_markers": True,
        "value_extract": True,
        "extract_mode": "exhaustive_total",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
        "extract_kv": True,
        "extract_tensor": True,
        "extract_entropy": True,
        "block_size": 0,
        "block_mode": "chars",
        "block_char_budget": 15000,
        "group_hash_buffer": 10,
        "short_hash": True,
        "pointer_format": "bracket",
        "extract_line_remove": True,
        "ignore_hash_prompt": True,
        "paste_strategy": "block_heading_params",
        "payload_mode": "ghost_projection",
        "frequent_only_rle": True,
        "drain_slug_masks": True,
        "drain_max_children": 10,
        "warning_extract": False,
        "skip_warning_extract": True,
    }


def build_v23_full_pipe_baseline_v3_cfg() -> dict:
    """Canonical v3 full pipeline config (lg CLI + v23_full_pipe_baseline_v3 experiment)."""
    return {
        **build_v23_base_cfg(),
        **baseline_v2_exp_cfg(),
        "entropy_delete": True,
        "paste_strategy": "block_heading_params",
        "prompt_key": "stream_noun",
        "truncate_warnings": False,
        "warning_extract": True,
        "skip_warning_extract": False,
    }
