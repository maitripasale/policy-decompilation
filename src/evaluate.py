"""
One evaluation protocol for every decompilation method and environment.

Given the original policy and a candidate (decompiled program or recompiled
network, anything mapping obs -> action), it reports:

  Open loop  (states visited by the ORIGINAL policy):
    - step_agreement_pct       : % of steps where candidate action == original
    - perfect_episodes         : episodes with 100% agreement (the pass condition)
  Closed loop (the CANDIDATE plays by itself, same seeds):
    - candidate_mean_return vs original_mean_return
    - closed_loop_agreement_pct: % of the candidate's own steps where the
                                 original would have chosen the same action
                                 (catches compounding errors / distribution shift)
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import gymnasium as gym
import numpy as np

ActionFn = Callable[[np.ndarray], int]


def _rollout(env, act: ActionFn, seed: int):
    obs, _ = env.reset(seed=seed)
    states, actions, total, done, truncated = [], [], 0.0, False, False
    while not done:
        a = int(act(obs))
        states.append(obs)
        actions.append(a)
        obs, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
        truncated = trunc and not term
    return states, actions, total, truncated


def collect_rollouts(env_id: str, policy: ActionFn, seeds: Sequence[int],
                     env_kwargs: Dict | None = None):
    """Records the original policy's episodes once so many candidates can reuse them."""
    env = gym.make(env_id, **(env_kwargs or {}))
    try:
        return {seed: _rollout(env, policy, seed) for seed in seeds}
    finally:
        env.close()


def evaluate_candidate(
    env_id: str,
    original: ActionFn,
    candidate: ActionFn,
    seeds: Sequence[int],
    env_kwargs: Dict | None = None,
    original_rollouts: Dict | None = None,
    closed_loop: bool = True,
) -> Dict[str, float]:
    env = gym.make(env_id, **(env_kwargs or {}))
    steps = matches = perfect = 0
    cl_steps = cl_matches = 0
    orig_returns, cand_returns, per_episode = [], [], []
    try:
        for seed in seeds:
            if original_rollouts is not None and seed in original_rollouts:
                states, actions, ret, _ = original_rollouts[seed]
            else:
                states, actions, ret, _ = _rollout(env, original, seed)
            ep_match = sum(int(candidate(s)) == a for s, a in zip(states, actions))
            steps += len(states)
            matches += ep_match
            perfect += int(ep_match == len(states))
            orig_returns.append(ret)
            per_episode.append(ep_match / max(len(states), 1))

            if closed_loop:
                c_states, c_actions, c_ret, _ = _rollout(env, candidate, seed)
                cl_steps += len(c_states)
                cl_matches += sum(int(original(s)) == a for s, a in zip(c_states, c_actions))
                cand_returns.append(c_ret)
    finally:
        env.close()

    result = {
        "num_episodes": len(seeds),
        "steps_evaluated": steps,
        "step_agreement_pct": round(100.0 * matches / max(steps, 1), 3),
        "perfect_episodes": perfect,
        "worst_episode_agreement_pct": round(100.0 * min(per_episode), 3) if per_episode else 100.0,
        "original_mean_return": round(float(np.mean(orig_returns)), 2),
    }
    if closed_loop:
        result["closed_loop_agreement_pct"] = round(100.0 * cl_matches / max(cl_steps, 1), 3)
        result["candidate_mean_return"] = round(float(np.mean(cand_returns)), 2)
    return result
