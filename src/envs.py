"""
Benchmark environment registry.

Each entry describes what the decompilers need to know about an environment:
readable feature names, action names, and the input box used for certified
(provably exact) decompilation, with a note on where each bound comes from.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    feature_names: List[str]
    action_names: List[str]
    # Box (lower, upper) over observations at which the agent acts.
    certified_bounds: Optional[Tuple[List[float], List[float]]] = None
    bounds_note: str = ""
    train_seeds: range = range(500, 530)     # states used to decompile
    test_seeds: range = range(1000, 1100)    # unseen states used to evaluate
    env_kwargs: Dict = field(default_factory=dict)


# CartPole-v1 terminates when |cart_x| > 2.4 or |pole_theta| > 12 deg, so every
# state where an action is taken satisfies those two bounds exactly.
# Velocities have no hard limit in the simulator; their bounds are an explicit
# assumption (several times the largest values seen from a trained agent) and
# the evaluation reports how many test states fall outside the box.
CARTPOLE = EnvSpec(
    env_id="CartPole-v1",
    feature_names=["cart_x", "cart_v", "pole_theta", "pole_omega"],
    action_names=["push_left", "push_right"],
    certified_bounds=([-2.4, -3.0, -0.2095, -3.5], [2.4, 3.0, 0.2095, 3.5]),
    bounds_note=("cart_x and pole_theta: termination limits (exact). "
                 "cart_v in [-3, 3] and pole_omega in [-3.5, 3.5]: assumed."),
)

REGISTRY: Dict[str, EnvSpec] = {CARTPOLE.env_id: CARTPOLE}


def get_spec(env_id: str) -> EnvSpec:
    if env_id not in REGISTRY:
        raise KeyError(f"No benchmark spec for {env_id!r}. Known: {sorted(REGISTRY)}")
    return REGISTRY[env_id]
