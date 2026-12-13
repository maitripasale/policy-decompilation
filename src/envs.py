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
    # Held-out final test: never used for any design choice; evaluated once per
    # reported result. Disjoint from train (500s), test (1000s) and the training
    # evaluation seeds (2000s).
    final_test_seeds: range = range(3000, 3100)
    env_kwargs: Dict = field(default_factory=dict)
    default_model: str = ""

    def model_path(self, training_seed: int = 0, version: Optional[str] = None) -> str:
        """Seed 0 is the registered model; seed k lives next to it as *_s<k>.pt.
        A retrained version lives in a subfolder: models/<env>/<version>/..."""
        path = self.default_model
        if version:
            folder, name = path.rsplit("/", 1)
            path = f"{folder}/{version}/{name}"
        if training_seed == 0:
            return path
        root, ext = path.rsplit(".", 1)
        return f"{root}_s{training_seed}.{ext}"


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
    default_model="models/CartPole-v1/ppo_16x8.pt",
)

# MountainCar-v0 clips position to [-1.2, 0.6] and velocity to [-0.07, 0.07]
# inside step(), so the observation space IS the reachable box: fully certified.
MOUNTAINCAR = EnvSpec(
    env_id="MountainCar-v0",
    feature_names=["position", "velocity"],
    action_names=["push_left", "no_push", "push_right"],
    certified_bounds=([-1.2, -0.07], [0.6, 0.07]),
    bounds_note="Simulator clips both features to these limits (exact).",
    default_model="models/MountainCar-v0/dqn_32x32.pt",
)

# Acrobot-v1 observes cos/sin of both joint angles (in [-1, 1]) and joint
# velocities clipped to [-4*pi, 4*pi] and [-9*pi, 9*pi]: fully certified.
_PI = 3.141592653589793
ACROBOT = EnvSpec(
    env_id="Acrobot-v1",
    feature_names=["cos_a1", "sin_a1", "cos_a2", "sin_a2", "vel_a1", "vel_a2"],
    action_names=["torque_neg", "torque_zero", "torque_pos"],
    certified_bounds=([-1, -1, -1, -1, -4 * _PI, -9 * _PI], [1, 1, 1, 1, 4 * _PI, 9 * _PI]),
    bounds_note="cos/sin are bounded by definition; simulator clips both velocities (exact).",
    default_model="models/Acrobot-v1/dqn_32x32.pt",
)

REGISTRY: Dict[str, EnvSpec] = {s.env_id: s for s in (CARTPOLE, MOUNTAINCAR, ACROBOT)}


def split_version(key: str) -> Tuple[str, Optional[str]]:
    """'MountainCar-v0_v2' -> ('MountainCar-v0', 'v2'); 'CartPole-v1' -> ('CartPole-v1', None).
    Gym ids never contain '_', so the first '_' separates a results-folder suffix."""
    base, _, suffix = key.partition("_")
    return base, (suffix or None)


def get_spec(env_id: str) -> EnvSpec:
    """Spec for an environment id, or for a versioned results key such as
    'MountainCar-v0_v2' (same environment, retrained agents)."""
    env_id = split_version(env_id)[0]
    if env_id not in REGISTRY:
        raise KeyError(f"No benchmark spec for {env_id!r}. Known: {sorted(REGISTRY)}")
    return REGISTRY[env_id]
