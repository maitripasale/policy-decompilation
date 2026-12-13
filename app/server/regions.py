"""
Region map for the "certified rules" program.

The saved program `weights certified rules` is an if/else tree over the input
features whose leaves are either `return <action>` (a region where the network
is proven to always choose that action) or `return exact_policy(obs)` (the
exact formula decides). This module reads that tree straight from the saved
source, so the map always shows exactly the code that was benchmarked, and
samples it on a 2D slice through the input space for the browser to draw.
"""
from __future__ import annotations

import ast
import threading
from typing import Dict, List, Optional

import numpy as np

from . import catalog

from envs import get_spec  # noqa: E402
from evaluate import collect_rollouts  # noqa: E402
from exact_decompiler import extract_linear_layers, forward_preactivations  # noqa: E402

METHOD = "weights certified rules"
GRID = 120
MAX_POINTS = 1500
_states: Dict = {}
_lock = threading.Lock()


class NotARulesProgram(ValueError):
    pass


def parse_rules(code: str, feature_names: List[str]) -> Dict:
    """The decision tree of the rules program as nested dicts:
    {"dim", "at", "left", "right"} or {"action": int | None} (None: exact formula)."""
    tree = ast.parse(code)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "exact_policy" for n in tree.body):
        # No rule was proven, so the saved program is the exact formula alone.
        return {"action": None}
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "decompiled_policy"), None)
    if fn is None:
        raise NotARulesProgram("No decompiled_policy function in the program.")
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    if body and isinstance(body[0], ast.Assign):
        body = body[1:]                       # the `x, y, ... = obs` line

    def node(stmts) -> Dict:
        if len(stmts) != 1:
            raise NotARulesProgram("Unexpected statements in a rules program.")
        s = stmts[0]
        if isinstance(s, ast.Return):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, int):
                return {"action": int(s.value.value)}
            if isinstance(s.value, ast.Call):
                return {"action": None}
            raise NotARulesProgram("A leaf must return an action or exact_policy(obs).")
        if isinstance(s, ast.If):
            t = s.test
            ok = (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and len(t.ops) == 1
                  and isinstance(t.ops[0], ast.LtE) and isinstance(t.comparators[0], (ast.Constant, ast.UnaryOp)))
            if not ok or t.left.id not in feature_names:
                raise NotARulesProgram("A split must look like `feature <= number`.")
            at = float(ast.literal_eval(t.comparators[0]))
            return {"dim": feature_names.index(t.left.id), "at": at,
                    "left": node(s.body), "right": node(s.orelse)}
        raise NotARulesProgram("Unexpected statement in a rules program.")

    if not body:
        raise NotARulesProgram("Empty program.")
    return node(body)


def leaf_action(tree: Dict, x: np.ndarray) -> Optional[int]:
    while "dim" in tree:
        tree = tree["left"] if x[tree["dim"]] <= tree["at"] else tree["right"]
    return tree["action"]


def count_rules(tree: Dict) -> int:
    if "dim" in tree:
        return count_rules(tree["left"]) + count_rules(tree["right"])
    return int(tree["action"] is not None)


def visited_states(env_id: str, seed: int, policy) -> np.ndarray:
    """States the agent visits on the decompilation seeds (what the map overlays)."""
    key = (env_id, seed)
    with _lock:
        if key not in _states:
            spec = get_spec(env_id)
            rolls = collect_rollouts(spec.env_id, lambda o: policy.get_action(o, deterministic=True),
                                     spec.train_seeds, spec.env_kwargs)
            _states[key] = np.concatenate([np.array(r[0]) for r in rolls.values()]).astype(np.float64)
        return _states[key]


def region_map(env_id: str, seed: int, x_dim: int, y_dim: int) -> Dict:
    spec = get_spec(env_id)
    names = spec.feature_names
    if not (0 <= x_dim < len(names) and 0 <= y_dim < len(names)) or x_dim == y_dim:
        raise ValueError("Pick two different features.")
    try:
        code = catalog.saved_program(env_id, seed, METHOD)
    except KeyError:
        raise NotARulesProgram(f"No certified rules program for {env_id} agent {seed}; re-run benchmark.py.") \
            from None
    tree = parse_rules(code, names)
    policy, _ = catalog.load_agent(env_id, seed)
    X = visited_states(env_id, seed, policy)

    lo, hi = (np.asarray(v, dtype=np.float64) for v in spec.certified_bounds)
    # Show the part of the box the agent actually uses (with a margin), so a
    # huge assumed box (CartPole velocities) does not squeeze the map.
    span = X.max(0) - X.min(0)
    v_lo = np.maximum(lo, X.min(0) - 0.15 * span - 1e-6)
    v_hi = np.minimum(hi, X.max(0) + 0.15 * span + 1e-6)
    fixed = np.median(X, axis=0)

    xs = np.linspace(v_lo[x_dim], v_hi[x_dim], GRID)
    ys = np.linspace(v_lo[y_dim], v_hi[y_dim], GRID)
    P = np.tile(fixed, (GRID * GRID, 1))
    gx, gy = np.meshgrid(xs, ys)               # row = y, column = x
    P[:, x_dim], P[:, y_dim] = gx.ravel(), gy.ravel()
    net = np.argmax(forward_preactivations(extract_linear_layers(policy), P)[1], axis=1)
    rule = np.array([leaf_action(tree, p) for p in P], dtype=object)
    rule_grid = [(-1 if a is None else int(a)) for a in rule]

    decided = np.array([leaf_action(tree, x) is not None for x in X])
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(MAX_POINTS, len(X)), replace=False)
    other = [i for i in range(len(names)) if i not in (x_dim, y_dim)]
    return {
        "env": env_id, "seed": seed, "grid": GRID,
        "x": {"dim": x_dim, "name": names[x_dim], "lo": float(xs[0]), "hi": float(xs[-1])},
        "y": {"dim": y_dim, "name": names[y_dim], "lo": float(ys[0]), "hi": float(ys[-1])},
        "fixed": [{"name": names[i], "value": float(fixed[i])} for i in other],
        "actions": spec.action_names,
        "rule": rule_grid, "network": [int(a) for a in net],
        "points": [[float(X[i, x_dim]), float(X[i, y_dim]), bool(decided[i])] for i in idx],
        "rules": count_rules(tree),
        "decided_pct": round(100.0 * float(decided.mean()), 2),
        "exact_slice": len(other) == 0,
    }
