"""CharsV22Config ablation registry tests."""

from log_guard.preprocess.chars_v22_config import (
    CHARS_V22_ABLATIONS,
    CHARS_V22_EXPERIMENT_IDS,
    DEFAULT_CHARS_DRAIN_SIM_TH,
    CharsV22Config,
)


def test_baseline_drain_defaults():
    cfg = CharsV22Config.baseline()
    assert cfg.drain_sim_th == DEFAULT_CHARS_DRAIN_SIM_TH == 0.7
    assert cfg.drain_depth == 8


def test_experiment_id_count():
    assert len(CHARS_V22_EXPERIMENT_IDS) == 2 + len(CHARS_V22_ABLATIONS)
    assert CHARS_V22_EXPERIMENT_IDS[0] == "chars_v22_baseline"
    assert CHARS_V22_EXPERIMENT_IDS[1] == "chars_baseline_v2"


def test_ablations_flip_from_baseline():
    base = CharsV22Config.baseline().to_exp_cfg()
    for abl_id, override in CHARS_V22_ABLATIONS.items():
        merged = {**base, **override}
        assert merged["chars_v22"] is True
        assert merged != base, abl_id
