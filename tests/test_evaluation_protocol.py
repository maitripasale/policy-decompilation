"""Tests for the evaluation protocol: intervals, seed bookkeeping and per-episode records."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from envs import REGISTRY, get_spec  # noqa: E402
from evaluate import (episode_bootstrap_interval, evaluate_candidate,  # noqa: E402
                      wilson_interval)
from train_sb3 import with_training_seed  # noqa: E402


# --- Wilson interval -----------------------------------------------------------

def test_wilson_matches_hand_computed_reference():
    # 7 of 10, z = 1.96, by hand: centre (0.7 + 0.19208) / 1.38416 = 0.64449,
    # half-width 1.96 * sqrt(0.021 + 0.0096040) / 1.38416 = 0.24773

    lo, hi = wilson_interval(7, 10)
    assert lo == pytest.approx(39.68, abs=0.02)
    assert hi == pytest.approx(89.22, abs=0.02)


def test_wilson_edges_stay_inside_0_100_and_are_not_degenerate():
    lo, hi = wilson_interval(100, 100)
    assert hi == 100.0 and 95.0 < lo < 100.0   # 100/100 still leaves real uncertainty
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0 and 0.0 < hi < 5.0
    assert wilson_interval(0, 0) == [0.0, 100.0]


# --- Episode bootstrap ---------------------------------------------------------

def test_bootstrap_is_exact_when_every_episode_agrees_equally():
    lo, hi = episode_bootstrap_interval([90, 45, 9], [100, 50, 10])
    assert lo == pytest.approx(90.0) and hi == pytest.approx(90.0)


def test_bootstrap_contains_pooled_rate_and_is_deterministic():
    rng = np.random.default_rng(1)
    lengths = rng.integers(50, 500, size=100)
    matches = (lengths * rng.uniform(0.8, 1.0, size=100)).astype(int)
    pooled = 100.0 * matches.sum() / lengths.sum()
    ci = episode_bootstrap_interval(matches, lengths)
    assert ci[0] <= pooled <= ci[1]
    assert ci == episode_bootstrap_interval(matches, lengths)  # fixed resampling seed


def test_bootstrap_resamples_episodes_not_steps():
    # Two long episodes, one perfect and one at 50%: an episode-level interval
    # must be wide (step-level resampling would wrongly make it narrow).
    lo, hi = episode_bootstrap_interval([1000, 500], [1000, 1000])
    assert hi - lo > 40.0


# --- Seeds and model paths -----------------------------------------------------

def test_seed_ranges_are_disjoint_for_every_environment():
    for spec in REGISTRY.values():
        sets = [set(spec.train_seeds), set(spec.test_seeds), set(spec.final_test_seeds), set(range(2000, 2020))]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                assert not sets[i] & sets[j], (spec.env_id, i, j)


def test_model_path_keeps_seed_zero_at_registered_path():
    spec = get_spec("MountainCar-v0")
    assert spec.model_path(0) == "models/MountainCar-v0/dqn_32x32.pt"
    assert spec.model_path(2) == "models/MountainCar-v0/dqn_32x32_s2.pt"


@pytest.mark.parametrize("env_id", sorted(REGISTRY))
def test_training_seed_override_matches_registry_paths(env_id):
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "configs", f"{env_id}.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    spec = get_spec(env_id)
    assert cfg["output"] == spec.model_path(0)
    for seed in (1, 2):
        new = with_training_seed(cfg, seed)
        assert new["seed"] == seed and new["output"] == spec.model_path(seed)
    assert cfg["seed"] == 0 and "_s" not in cfg["output"]  # original config left untouched
    assert with_training_seed(cfg, 0)["output"] == cfg["output"]


# --- Per-episode record --------------------------------------------------------

def test_evaluate_candidate_reports_intervals_and_per_episode_agreement():
    import gymnasium as gym  # noqa: F401  (CartPole is part of gymnasium)

    def original(o):
        return int(o[2] + 0.3 * o[3] > 0)

    def candidate(o):  # disagrees whenever the pole is far right
        return 0 if o[2] > 0.05 else original(o)

    seeds = range(1000, 1010)
    m = evaluate_candidate("CartPole-v1", original, candidate, seeds)
    assert len(m["episode_agreement_pct"]) == len(seeds)
    assert m["perfect_episodes"] == sum(a == 100.0 for a in m["episode_agreement_pct"])
    lo, hi = m["step_agreement_ci95"]
    assert lo <= m["step_agreement_pct"] <= hi
    lo, hi = m["perfect_episodes_ci95"]
    assert lo <= 100.0 * m["perfect_episodes"] / len(seeds) <= hi

    same = evaluate_candidate("CartPole-v1", original, original, seeds)
    assert same["step_agreement_pct"] == 100.0 and same["perfect_episodes"] == len(seeds)
    assert same["step_agreement_ci95"] == [100.0, 100.0]
