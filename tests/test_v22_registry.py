"""Registry wiring for v0.22 experiments."""

from experiments.registry import EXPERIMENTS, V22_EXPERIMENT_IDS


def test_all_v22_experiments_registered():
    for exp_id in V22_EXPERIMENT_IDS:
        assert exp_id in EXPERIMENTS
        assert EXPERIMENTS[exp_id].get("chars_v22") is True


def test_baseline_drain_sim():
    assert EXPERIMENTS["chars_v22_baseline"]["drain_sim_th"] == 0.7


def test_baseline_v2_registered():
    assert "chars_baseline_v2" in EXPERIMENTS
    assert EXPERIMENTS["chars_baseline_v2"]["kv_freq_skip_threshold"] == 25
    assert EXPERIMENTS["chars_baseline_v2"]["max_hash_groups"] == 10


def test_v21_full_pipe_baseline_v2_registered():
    assert "v21_full_pipe_baseline_v2" in EXPERIMENTS
    assert EXPERIMENTS["v21_full_pipe_baseline_v2"].get("drain_kv_merge") is False


def test_v23_full_pipe_baseline_v3_registered():
    from experiments.registry import V23_EXPERIMENT_IDS

    assert "v23_full_pipe_baseline_v3" in V23_EXPERIMENT_IDS
    assert EXPERIMENTS["v23_full_pipe_baseline_v3"].get("length_route_v23") is True
