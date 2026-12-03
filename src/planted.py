"""
Planted-program validation: does the decompiler recover a rule we KNOW?

1. A ground-truth rule is written by hand (`PlantedRule`).
2. A ReLU MLP is trained (supervised) to imitate it on states from the
   environment box and from the rule's own rollouts.
3. The network is decompiled without access to the rule.
4. We check that (a) the certified program equals the network, and (b) the
   simplified programs recover the rule: which features matter, the direction
   of the decision boundary, and agreement with the rule itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from agents import MLPPolicy


@dataclass
class PlantedRule:
    name: str
    env_id: str
    feature_names: List[str]
    bounds: Tuple[Sequence[float], Sequence[float]]
    fn: Callable[[np.ndarray], int]
    source: str                                   # the rule as written, for the report
    linear_direction: Optional[Dict[str, float]] = None   # for linear rules: boundary normal
    pair: Tuple[int, int] = (1, 0)                # actions whose score difference is the boundary
    features_used: Optional[List[str]] = None


def rollout_states(env_id: str, act: Callable, seeds: Sequence[int]) -> np.ndarray:
    env = gym.make(env_id)
    out = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            done = False
            while not done:
                out.append(obs)
                obs, _, term, trunc, _ = env.step(int(act(obs)))
                done = term or trunc
    finally:
        env.close()
    return np.asarray(out, dtype=np.float32)


def train_imitator(rule: PlantedRule, hidden_dims=(16, 16), n_box: int = 40000,
                   rollout_seeds=range(3000, 3030), epochs: int = 400, seed: int = 0) -> Tuple[MLPPolicy, Dict]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lo, hi = (np.asarray(b, dtype=np.float32) for b in rule.bounds)
    X_box = rng.uniform(lo, hi, size=(n_box, len(lo))).astype(np.float32)
    X_roll = rollout_states(rule.env_id, rule.fn, rollout_seeds)
    X = np.concatenate([X_box, X_roll])
    y = np.array([rule.fn(x) for x in X])

    env = gym.make(rule.env_id)
    act_dim = env.action_space.n
    env.close()
    net = MLPPolicy(len(lo), hidden_dims, act_dim)
    # Normalise inside the first layer's training only by scaling the data;
    # weights are trained on raw inputs so the decompiled code uses raw units.
    scale = torch.as_tensor(1.0 / np.maximum(hi - lo, 1e-8))
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 2048):
            idx = perm[i:i + 2048]
            opt.zero_grad()
            # Inputs are pre-scaled for conditioning, then the scale is folded
            # back into the first layer after training (exact).
            loss = loss_fn(net(Xt[idx] * scale), yt[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        first = net.net[0]
        first.weight.mul_(scale.to(first.weight.dtype))
    net.eval()
    with torch.no_grad():
        acc = float((net(Xt).argmax(1) == yt).float().mean())
    return net, {"train_states": int(len(X)), "train_accuracy": acc}


def agreement(fn_a: Callable, fn_b: Callable, X: np.ndarray) -> float:
    return float(np.mean([int(fn_a(x)) == int(fn_b(x)) for x in X]))


def boundary_direction(decompiled_code_exprs, rule: PlantedRule) -> Optional[Dict[str, float]]:
    """For a 0-neuron program: normalised coefficients of score_a - score_b."""
    exprs = decompiled_code_exprs
    a, b = rule.pair
    if "score" in exprs:
        coef, _ = exprs["score"]
        if (a, b) == (0, 1):
            coef = {k: -v for k, v in coef.items()}
    else:
        ca, _ = exprs[f"logit_{a}"]
        cb, _ = exprs[f"logit_{b}"]
        coef = {k: ca.get(k, 0.0) - cb.get(k, 0.0) for k in set(ca) | set(cb)}
    coef = {k: coef.get(k, 0.0) for k in rule.feature_names}
    norm = float(np.sqrt(sum(v * v for v in coef.values())))
    return {k: v / norm for k, v in coef.items()} if norm > 0 else None


def cosine(d1: Dict[str, float], d2: Dict[str, float]) -> float:
    keys = sorted(set(d1) | set(d2))
    v1 = np.array([d1.get(k, 0.0) for k in keys])
    v2 = np.array([d2.get(k, 0.0) for k in keys])
    return float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))


# -----------------------------------------------------------------------------
# The planted rules
# -----------------------------------------------------------------------------
CP_BOUNDS = ([-2.4, -3.0, -0.2095, -3.5], [2.4, 3.0, 0.2095, 3.5])
CP_FEATURES = ["cart_x", "cart_v", "pole_theta", "pole_omega"]
MC_BOUNDS = ([-1.2, -0.07], [0.6, 0.07])
MC_FEATURES = ["position", "velocity"]

RULES = [
    PlantedRule(
        name="cartpole_linear",
        env_id="CartPole-v1", feature_names=CP_FEATURES, bounds=CP_BOUNDS,
        fn=lambda o: int(o[2] + 0.3 * o[3] > 0),
        source="push_right if pole_theta + 0.3*pole_omega > 0",
        linear_direction={"pole_theta": 1.0, "pole_omega": 0.3},
        pair=(1, 0), features_used=["pole_theta", "pole_omega"],
    ),
    PlantedRule(
        name="mountaincar_momentum",
        env_id="MountainCar-v0", feature_names=MC_FEATURES, bounds=MC_BOUNDS,
        fn=lambda o: 2 if o[1] > 0 else 0,
        source="push_right if velocity > 0 else push_left",
        linear_direction={"velocity": 1.0},
        pair=(2, 0), features_used=["velocity"],
    ),
    PlantedRule(
        name="cartpole_piecewise",
        env_id="CartPole-v1", feature_names=CP_FEATURES, bounds=CP_BOUNDS,
        fn=lambda o: int(o[3] > 0) if abs(o[2]) < 0.05 else int(o[2] > 0),
        source="if |pole_theta| < 0.05: push_right if pole_omega > 0  else: push_right if pole_theta > 0",
        linear_direction=None,
        pair=(1, 0), features_used=["pole_theta", "pole_omega"],
    ),
]
