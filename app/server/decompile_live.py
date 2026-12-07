"""
Decompile a trained network on request (used by the rounding explorer).

The decompiler is fitted once per agent on the same decompilation states and
certified box as the benchmark, then `code(digits)` regenerates the program
with coefficients rounded to any number of significant digits.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional

import numpy as np

from envs import get_spec  # noqa: E402
from evaluate import collect_rollouts  # noqa: E402
from exact_decompiler import ExactReLUDecompiler, count_ast_nodes  # noqa: E402

_fitted: Dict = {}
_lock = threading.Lock()


def float32_box(bounds):
    """Same widening as benchmark.float32_box (observations are float32)."""
    lo = np.nextafter(np.asarray(bounds[0], dtype=np.float32), np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(np.asarray(bounds[1], dtype=np.float32), np.float32(np.inf)).astype(np.float64)
    return lo, hi


def fitted_decompiler(env_id: str, seed: int, policy, certified: bool = True) -> ExactReLUDecompiler:
    key = (env_id, seed, certified)
    with _lock:
        if key not in _fitted:
            spec = get_spec(env_id)
            original = lambda o: policy.get_action(o, deterministic=True)
            rolls = collect_rollouts(spec.env_id, original, spec.train_seeds, spec.env_kwargs)
            X = np.concatenate([np.array(r[0]) for r in rolls.values()]).astype(np.float64)
            bounds = float32_box(spec.certified_bounds) if certified and spec.certified_bounds else None
            _fitted[key] = ExactReLUDecompiler(policy, spec.feature_names).fit(X, bounds)
        return _fitted[key]


def decompile(env_id: str, seed: int, policy, digits: Optional[int], certified: bool = True) -> Dict:
    dec = fitted_decompiler(env_id, seed, policy, certified)
    code = dec.code(digits)
    return {"code": code, "ast_nodes": count_ast_nodes(code), "digits": digits,
            "mode": "certified" if certified else "empirical", "neurons": dec.summary()}
