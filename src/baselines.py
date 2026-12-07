"""
Reference policies that every decompiled program is compared against.

    random      : uniform random action (fixed RNG seed). Lower bound: what
                  agreement does chance alone give?
    hand rule   : one human-written line per environment, fixed before any
                  result was seen (not tuned on test seeds). Shows how much of
                  the agent is "the obvious rule", and what a program gains
                  over it.

Each baseline is a Python program in the same style as the decompiled ones,
so program size (AST nodes) is comparable.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from exact_decompiler import compile_code

# env_id -> (description, program source)
HAND_RULES: Dict[str, Tuple[str, str]] = {
    "CartPole-v1": (
        "Push towards the side the pole is falling: pole angle plus its angular velocity.",
        "def decompiled_policy(obs):\n"
        "    cart_x, cart_v, pole_theta, pole_omega = obs\n"
        "    return 1 if pole_theta + pole_omega > 0 else 0\n",
    ),
    "MountainCar-v0": (
        "Energy pumping: push in the direction the car is already moving.",
        "def decompiled_policy(obs):\n"
        "    position, velocity = obs\n"
        "    return 2 if velocity > 0 else 0\n",
    ),
    "Acrobot-v1": (
        "Energy pumping: apply torque in the direction the first link is swinging.",
        "def decompiled_policy(obs):\n"
        "    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs\n"
        "    return 2 if vel_a1 > 0 else 0\n",
    ),
}


def hand_rule(env_id: str):
    """(description, source, callable) for the environment's hand-written rule."""
    desc, code = HAND_RULES[env_id]
    return desc, code, compile_code(code)


def random_policy(n_actions: int, seed: int = 0) -> Tuple[str, Callable]:
    """Uniform random actions from a fixed generator (reproducible)."""
    rng = np.random.default_rng(seed)
    code = ("import random\n\n"
            "def decompiled_policy(obs):\n"
            f"    return random.randrange({n_actions})\n")
    return code, lambda obs: int(rng.integers(n_actions))
