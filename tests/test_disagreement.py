import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from baselines import HAND_RULES, hand_rule, random_policy  # noqa: E402
from disagreement import (categorise, disagreement_profile, float32_ties,  # noqa: E402
                          output_gaps, program_disagreements, switch_mask)
from envs import REGISTRY  # noqa: E402


def test_output_gaps_best_minus_second_best():
    logits = np.array([[1.0, 3.0, 2.5], [0.0, -1.0, 4.0], [2.0, 2.0, 0.0]])
    assert output_gaps(logits) == pytest.approx([0.5, 4.0, 0.0])


def test_switch_mask_marks_two_steps_either_side_of_a_change():
    actions = [0, 0, 0, 0, 1, 1, 1, 1, 1]
    #          change between index 3 and 4 -> indices 2..5 are within 2 steps
    assert switch_mask(actions).tolist() == [False, False, True, True, True, True, False, False, False]
    assert not switch_mask([1, 1, 1]).any()
    assert switch_mask([0, 1]).all()
    assert switch_mask([0]).tolist() == [False]


def test_categorise_priority_rare_over_close_over_switch():
    states = np.array([[0.0], [5.0], [0.0], [0.0], [5.0]])
    gaps = np.array([1.0, 1.0, 0.01, 1.0, 0.01])
    switch = np.array([False, False, True, True, True])
    labels = categorise(states, gaps, switch, np.array([-1.0]), np.array([1.0]), gap_threshold=0.1)
    assert labels.tolist() == ["other", "rare_state", "close_call", "switch_moment", "rare_state"]


def test_float32_ties_detects_equal_outputs_up_to_rounding():
    one_ulp = float(np.spacing(np.float32(7.286696)))
    scores = np.array([[-7.2872047, -7.286696, -7.286696],                 # exact float32 tie
                       [-7.2872047, -7.286696, -7.286696 + 2 * one_ulp],    # 2 ulps apart: tie
                       [-7.2872047, -7.286696, -7.2866],                    # ~100 ulps apart
                       [0.0, 1.0, -3.0]], dtype=np.float32)
    assert float32_ties(scores).tolist() == [True, True, False, False]


def test_float_tie_has_highest_priority():
    states = np.array([[5.0], [0.0]])
    labels = categorise(states, np.array([0.0, 0.0]), np.array([True, True]),
                        np.array([-1.0]), np.array([1.0]), gap_threshold=0.1,
                        ties=np.array([True, False]))
    assert labels.tolist() == ["float_tie", "close_call"]


def test_profile_enrichment_and_error_rate():
    labels = np.array(["close_call"] * 10 + ["other"] * 90, dtype=object)
    disagree = np.zeros(100, dtype=bool)
    disagree[:4] = True        # 4 errors, all at close calls (10% of steps)
    p = disagreement_profile(labels, disagree)
    cc = p["categories"]["close_call"]
    assert p["disagreements"] == 4
    assert cc["share_of_disagreements_pct"] == 100.0 and cc["share_of_all_steps_pct"] == 10.0
    assert cc["enrichment"] == 10.0 and cc["error_rate_in_category_pct"] == 40.0
    assert p["categories"]["other"]["enrichment"] == 0.0
    assert p["categories"]["rare_state"]["enrichment"] is None   # category never occurs


def test_profile_with_no_disagreements():
    p = disagreement_profile(np.array(["other"] * 5, dtype=object), np.zeros(5, dtype=bool))
    assert p["disagreements"] == 0
    assert all(c["enrichment"] is None for c in p["categories"].values())


def test_program_disagreements_counts_against_recorded_actions():
    episodes = [([np.array([1.0]), np.array([-1.0])], [1, 0], 2.0, False),
                ([np.array([2.0])], [0], 1.0, False)]
    labels = [np.array(["other", "other"], dtype=object), np.array(["close_call"], dtype=object)]
    p = program_disagreements(lambda s: int(s[0] > 0), episodes, labels)
    assert p["steps"] == 3 and p["disagreements"] == 1
    assert p["categories"]["close_call"]["disagreements"] == 1


@pytest.mark.parametrize("env_id", sorted(REGISTRY))
def test_every_environment_has_a_valid_hand_rule(env_id):
    import gymnasium as gym
    desc, code, fn = hand_rule(env_id)
    assert desc and "def decompiled_policy(obs):" in code
    env = gym.make(env_id)
    obs, _ = env.reset(seed=0)
    assert env.action_space.contains(int(fn(obs)))
    env.close()
    assert set(HAND_RULES) == set(REGISTRY)


def test_random_baseline_is_reproducible_and_in_range():
    _, a = random_policy(3, seed=0)
    _, b = random_policy(3, seed=0)
    xs = [a(None) for _ in range(200)]
    assert xs == [b(None) for _ in range(200)]
    assert set(xs) == {0, 1, 2}
