"""v0.23 four-tier length routing gates."""

from log_guard.preprocess.pipe_config import (
    V23_MEDIUM_MAX,
    V23_SHORT_MAX,
    V23_VERY_SHORT_MAX,
    PipeRoute,
    allows_ghost,
    allows_llm,
    allows_trace,
    allows_value_extract,
    default_drain_sim_th,
    ghost_mask_mode,
    route_after_soft_clean,
    route_v23,
)


def test_route_v23_thresholds():
    assert route_v23(V23_VERY_SHORT_MAX - 1) is PipeRoute.VERY_SHORT
    assert route_v23(V23_VERY_SHORT_MAX) is PipeRoute.SHORT
    assert route_v23(V23_SHORT_MAX - 1) is PipeRoute.SHORT
    assert route_v23(V23_SHORT_MAX) is PipeRoute.MEDIUM
    assert route_v23(V23_MEDIUM_MAX - 1) is PipeRoute.MEDIUM
    assert route_v23(V23_MEDIUM_MAX) is PipeRoute.FULL


def test_legacy_route_unchanged():
    from log_guard.preprocess.pipe_config import GHOST_ONLY_MIN_CHARS, SUMMARIZE_MIN_CHARS

    assert route_after_soft_clean(GHOST_ONLY_MIN_CHARS - 1) is PipeRoute.STOP
    assert route_after_soft_clean(SUMMARIZE_MIN_CHARS) is PipeRoute.FULL


def test_allows_value_extract_only_on_full():
    assert allows_value_extract(PipeRoute.FULL) is True
    assert allows_value_extract(PipeRoute.MEDIUM) is False
    assert allows_value_extract(PipeRoute.SHORT) is False
    assert allows_value_extract(PipeRoute.VERY_SHORT) is False
    assert allows_value_extract(PipeRoute.MEDIUM, force_kv_extract=True) is True


def test_allows_ghost_medium_and_full():
    assert allows_ghost(PipeRoute.MEDIUM) is True
    assert allows_ghost(PipeRoute.FULL) is True
    assert allows_ghost(PipeRoute.SHORT) is True
    assert allows_ghost(PipeRoute.SHORT, force_no_ghost=True) is False
    assert allows_ghost(PipeRoute.MEDIUM, force_no_ghost=True) is False


def test_allows_llm_medium_and_full_unless_forced():
    assert allows_llm(PipeRoute.FULL) is True
    assert allows_llm(PipeRoute.MEDIUM) is True
    assert allows_llm(PipeRoute.SHORT) is False
    assert allows_llm(PipeRoute.SHORT, force_llm=True) is True


def test_default_drain_sim_th():
    assert default_drain_sim_th(PipeRoute.MEDIUM) == 0.8
    assert default_drain_sim_th(PipeRoute.FULL) == 0.5
    assert default_drain_sim_th(PipeRoute.SHORT) is None


def test_ghost_mask_mode():
    assert ghost_mask_mode(PipeRoute.MEDIUM) == "drain_instructions_only"
    assert ghost_mask_mode(PipeRoute.FULL) == "in_place"


def test_allows_trace_respects_skip_flags():
    assert allows_trace({"stacktrace_mode": "schema_det_telegraphic"}) is True
    assert allows_trace({"stacktrace_mode": None}) is False
    assert allows_trace({"stacktrace_mode": "x", "skip_stacktrace_extract": True}) is False
