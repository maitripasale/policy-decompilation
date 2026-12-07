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


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054):
    """95% Wilson score interval for a binomial proportion (returned in %)."""
    if n == 0:
        return [0.0, 100.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(100.0 * max(0.0, centre - half), 3), round(100.0 * min(1.0, centre + half), 3)]


def episode_bootstrap_interval(matches, lengths, reps: int = 2000, seed: int = 0):
    """95% interval for pooled step agreement, resampling whole episodes.

    Steps inside one episode are strongly correlated, so resampling steps would
    understate the uncertainty; episodes are the independent unit.
    """
    matches = np.asarray(matches, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    if len(matches) == 0:
        return [0.0, 100.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(matches), size=(reps, len(matches)))
    rates = matches[idx].sum(axis=1) / np.maximum(lengths[idx].sum(axis=1), 1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return [round(100.0 * float(lo), 3), round(100.0 * float(hi), 3)]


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
    ep_matches, ep_lengths = [], []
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
            ep_matches.append(ep_match)
            ep_lengths.append(len(states))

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
        "step_agreement_ci95": episode_bootstrap_interval(ep_matches, ep_lengths),
        "perfect_episodes": perfect,
        "perfect_episodes_ci95": wilson_interval(perfect, len(seeds)),
        "episode_agreement_pct": [round(100.0 * m / max(n, 1), 3) for m, n in zip(ep_matches, ep_lengths)],
        "worst_episode_agreement_pct": round(100.0 * min(per_episode), 3) if per_episode else 100.0,
        "original_mean_return": round(float(np.mean(orig_returns)), 2),
    }
    if closed_loop:
        result["closed_loop_agreement_pct"] = round(100.0 * cl_matches / max(cl_steps, 1), 3)
        result["candidate_mean_return"] = round(float(np.mean(cand_returns)), 2)
    return result
