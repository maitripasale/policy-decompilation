"""
Compact certified decompiler: tighter proofs and certified decision rules.

`ExactReLUDecompiler` (certified mode) proves one program exact on the whole
input box using interval bounds. This module keeps that guarantee and adds two
sound improvements:

    1. Tighter bounds. `linear_bounds` (CROWN / DeepPoly-style backward linear
       relaxation, intersected with interval bounds, so never looser) proves
       more neurons dead or always-on over the box. Those fold away, so the
       exact formula itself gets shorter ("weights certified tight").

    2. Certified rules. The box is split into regions (bisection). Where the
       bounds prove that one action beats every other action by more than a
       margin everywhere in a region, the program answers with a one-line rule
       (`return action`). Everywhere else it falls through to the exact
       formula. The result reads like a decision tree, but every rule is a
       proof over a whole region, not a fit to sampled states.

The program equals the network's decision (argmax, ties to the lowest index)
on the entire box, the same guarantee as certified mode. Sampled states only
choose where to split; they never decide correctness.

Why not split until each region has its own short formula? Tried first: on
CartPole the neurons' switching planes all cross the visited states, so every
region still needs nearly the whole formula and the total code grew from 1,650
to 66,000 AST nodes at 64 regions. Writing the exact formula once and adding
rules in front of it is what keeps the program short.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from exact_decompiler import (ALWAYS_ON, DEAD, SWITCHING, compile_code, count_ast_nodes, extract_linear_layers,
                              fold_network, generate_code, interval_bounds)

# A rule is certified only if the winning score leads by more than this margin
# everywhere in its region, so float32 rounding inside the original network
# cannot turn a certified win into a tie.
DEFAULT_MARGIN = 1e-4


# -----------------------------------------------------------------------------
# Bounds
# -----------------------------------------------------------------------------
def _relaxation(lo: np.ndarray, hi: np.ndarray):
    """Linear bounds a_l*z <= relu(z) <= a_u*z + c_u for z in [lo, hi]."""
    a_u = np.zeros_like(lo)
    c_u = np.zeros_like(lo)
    a_l = np.zeros_like(lo)
    on = lo >= 0
    a_u[on], a_l[on] = 1.0, 1.0
    unstable = (lo < 0) & (hi > 0)
    if unstable.any():
        l, u = lo[unstable], hi[unstable]
        a_u[unstable] = u / (u - l)
        c_u[unstable] = -u * l / (u - l)
        a_l[unstable] = (u >= -l).astype(np.float64)   # adaptive lower slope (0 or 1)
    return a_l, a_u, c_u


def _backsub(layers, relax, depth: int, C: np.ndarray, lo_in, hi_in):
    """(lower, upper) bounds of C @ z over the box, where z is the
    pre-activation of hidden layer `depth` (0-based), or the logits when
    depth == len(layers) - 1. `relax` holds the relaxations of layers < depth."""
    center, radius = (lo_in + hi_in) / 2.0, (hi_in - lo_in) / 2.0
    res = []
    for sign in (1.0, -1.0):           # upper bound of C z, then of -C z
        A = sign * C
        W, b = layers[depth]
        const = A @ b
        A = A @ W
        for j in range(depth - 1, -1, -1):
            a_l, a_u, c_u = relax[j]
            Ap, An = np.maximum(A, 0.0), np.minimum(A, 0.0)
            const = const + Ap @ c_u
            A = Ap * a_u + An * a_l
            W, b = layers[j]
            const = const + A @ b
            A = A @ W
        res.append(A @ center + np.abs(A) @ radius + const)
    return -res[1], res[0]


def linear_bounds(layers, lower, upper) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Sound bounds on every hidden layer's pre-activations over the box
    [lower, upper]. Same format as `interval_bounds` and never looser: each
    bound is the tighter of the interval bound and the linear-relaxation bound.
    """
    lo_in = np.asarray(lower, dtype=np.float64)
    hi_in = np.asarray(upper, dtype=np.float64)
    ibp = interval_bounds(layers, lo_in, hi_in)
    bounds, relax = [], []
    for k in range(len(layers) - 1):
        if k == 0:
            lo, hi = ibp[0]                     # exact for the first layer
        else:
            n = layers[k][0].shape[0]
            lo, hi = _backsub(layers, relax, k, np.eye(n), lo_in, hi_in)
            lo, hi = np.maximum(lo, ibp[k][0]), np.minimum(hi, ibp[k][1])
        bounds.append((lo, hi))
        relax.append(_relaxation(lo, hi))
    return bounds


def logit_gap_upper(layers, bounds, lower, upper) -> np.ndarray:
    """U[a, b] = an upper bound of logit_b - logit_a over the box (diagonal 0).
    Action a provably beats b everywhere in the box when U[a, b] < 0."""
    lo_in = np.asarray(lower, dtype=np.float64)
    hi_in = np.asarray(upper, dtype=np.float64)
    relax = [_relaxation(lo, hi) for lo, hi in bounds]
    n = layers[-1][0].shape[0]
    rows, pairs = [], []
    for a in range(n):
        for b in range(n):
            if a != b:
                c = np.zeros(n)
                c[b], c[a] = 1.0, -1.0
                rows.append(c)
                pairs.append((a, b))
    _, up = _backsub(layers, relax, len(layers) - 1, np.array(rows), lo_in, hi_in)
    U = np.zeros((n, n))
    for (a, b), u in zip(pairs, up):
        U[a, b] = u
    return U


def statuses_from_bounds(bounds) -> Dict[str, str]:
    status = {}
    for li, (lo, hi) in enumerate(bounds, start=1):
        for j in range(len(lo)):
            status[f"L{li}_N{j}"] = DEAD if hi[j] <= 0.0 else ALWAYS_ON if lo[j] > 0.0 else SWITCHING
    return status


def count_status(status: Dict[str, str]) -> Dict[str, int]:
    counts = {DEAD: 0, ALWAYS_ON: 0, SWITCHING: 0}
    for s in status.values():
        counts[s] += 1
    return counts


# -----------------------------------------------------------------------------
# Regions
# -----------------------------------------------------------------------------
@dataclass(eq=False)
class Region:
    lo: np.ndarray
    hi: np.ndarray
    depth: int = 0
    winner: Optional[int] = None    # action proven to win everywhere in the region
    gap: float = np.inf             # how far from a proof (< -margin means proven)
    n_states: int = 0               # reference states inside (guides splitting only)
    split_dim: Optional[int] = None
    split_at: Optional[float] = None
    left: Optional["Region"] = None
    right: Optional["Region"] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class CompactCertifiedDecompiler:
    """
    Usage:
        dec = CompactCertifiedDecompiler(policy, feature_names, action_names)
        dec.fit(reference_states, (lower, upper), max_splits=31)
        dec.exact_code()    # exact formula, folded with the tighter bounds
        dec.code()          # certified rules + the exact formula as fallback
    """

    def __init__(self, policy, feature_names: Optional[Sequence[str]] = None,
                 action_names: Optional[Sequence[str]] = None, margin: float = DEFAULT_MARGIN):
        self.layers = extract_linear_layers(policy)
        obs_dim = self.layers[0][0].shape[1]
        self.n_actions = self.layers[-1][0].shape[0]
        self.feature_names = list(feature_names) if feature_names else [f"s{i}" for i in range(obs_dim)]
        if len(self.feature_names) != obs_dim:
            raise ValueError(f"Got {len(self.feature_names)} feature names for {obs_dim} inputs.")
        self.action_names = list(action_names) if action_names else None
        self.margin = float(margin)
        self.reference: Optional[np.ndarray] = None
        self.root: Optional[Region] = None
        self.tree: Optional[Region] = None
        self.history: List[Dict] = []

    # -- one region ---------------------------------------------------------------
    def _analyse(self, lo, hi, depth: int) -> Region:
        r = Region(np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64), depth)
        bounds = linear_bounds(self.layers, r.lo, r.hi)
        U = logit_gap_upper(self.layers, bounds, r.lo, r.hi)
        worst = [max(U[a, b] for b in range(self.n_actions) if b != a) for a in range(self.n_actions)]
        best = int(np.argmin(worst))
        r.gap = float(worst[best])
        if r.gap < -self.margin:
            r.winner = best
        if self.reference is not None:
            r.n_states = int(np.all((self.reference >= r.lo) & (self.reference <= r.hi), axis=1).sum())
        return r

    def _children(self, r: Region, dim: int, at: float) -> Tuple[Region, Region]:
        lhi, rlo = r.hi.copy(), r.lo.copy()
        lhi[dim], rlo[dim] = at, at
        return self._analyse(r.lo, lhi, r.depth + 1), self._analyse(rlo, r.hi, r.depth + 1)

    def _split_points(self, r: Region, dim: int) -> List[float]:
        """Midpoint of the region, plus the quartiles of the reference states
        inside it (rounded to 3 significant digits so thresholds read well).
        Where to cut never affects soundness: both halves are proven anyway."""
        pts = [float((r.lo[dim] + r.hi[dim]) / 2.0)]
        inside = self.reference[np.all((self.reference >= r.lo) & (self.reference <= r.hi), axis=1), dim]
        if len(inside) >= 4:
            for q in (25, 50, 75):
                pts.append(float(f"{np.percentile(inside, q):.3g}"))
        return sorted({p for p in pts if r.lo[dim] < p < r.hi[dim]})

    # -- fitting --------------------------------------------------------------------
    def fit(self, reference_states, input_bounds, max_splits: int = 31,
            max_depth: int = 24) -> "CompactCertifiedDecompiler":
        """
        Best-first splitting: the open region holding the most reference
        states is bisected along the dimension that leaves the fewest states
        undecided (ties: smallest remaining gap). Subtrees without any
        certified rule are then collapsed into a single fall-through.
        """
        X = np.asarray(reference_states, dtype=np.float64)
        lo, hi = (np.asarray(v, dtype=np.float64) for v in input_bounds)
        if np.any((X < lo) | (X > hi)):
            raise ValueError("reference states lie outside input_bounds")
        self.reference, self.input_bounds = X, (lo, hi)
        self.bounds = linear_bounds(self.layers, lo, hi)
        self.status = statuses_from_bounds(self.bounds)
        self.folded = self._fold_shortest(self.status)

        root = self._analyse(lo, hi, 0)
        self.root, leaves, self.history = root, [root], []
        for step in range(max_splits + 1):
            self.tree = self._prune(root)
            self.history.append({"splits": step, "rules": self._count(self.tree)[1],
                                 "decided_pct": round(100.0 * float(self.decided(X).mean()), 2),
                                 "ast_nodes": count_ast_nodes(self.code())})
            if step == max_splits:
                break
            open_leaves = [l for l in leaves if l.winner is None and l.depth < max_depth and l.n_states > 0]
            if not open_leaves:
                break
            target = max(open_leaves, key=lambda l: (l.n_states, -l.depth))
            best = None
            for d in range(len(lo)):
                for at in self._split_points(target, d):
                    a, b = self._children(target, d, at)
                    undecided = sum(c.n_states for c in (a, b) if c.winner is None)
                    # Ties: prefer the cut whose states sit closest to a proof.
                    closeness = sum(c.n_states * max(c.gap, 0.0) for c in (a, b))
                    key = (undecided, closeness)
                    if best is None or key < best[0]:
                        best = (key, d, at, a, b)
            if best is None:
                break
            _, d, at, a, b = best
            target.split_dim, target.split_at = d, at
            target.left, target.right = a, b
            leaves.remove(target)
            leaves.extend([a, b])
        self.tree = self._prune(root)
        return self

    def _fold_shortest(self, status: Dict[str, str]):
        """Fold with the proven statuses, but keep an always-on neuron as its
        own line when inlining it would make the code longer: inlining copies
        its formula into every neuron of the next layer. Keeping it as
        max(0, z) is still exact, because z > 0 is proven on the whole box."""
        size = lambda st: count_ast_nodes(generate_code(fold_network(self.layers, self.feature_names, st)))  # noqa: E731
        chosen = dict(status)
        best = size(chosen)
        for name in [n for n, s in status.items() if s == ALWAYS_ON]:
            trial = dict(chosen)
            trial[name] = SWITCHING
            n_trial = size(trial)
            if n_trial < best:
                chosen, best = trial, n_trial
        # Never longer than folding with interval bounds alone (also sound).
        ibp = statuses_from_bounds(interval_bounds(self.layers, *self.input_bounds))
        if size(ibp) < best:
            chosen = ibp
        self.code_status = chosen
        return fold_network(self.layers, self.feature_names, chosen)

    # -- tree helpers -----------------------------------------------------------------
    def _prune(self, r: Region) -> Region:
        """Copy of the tree where siblings with the same outcome (same proven
        action, or both falling through) are merged into one region."""
        if r.is_leaf:
            return r
        left, right = self._prune(r.left), self._prune(r.right)
        if left.is_leaf and right.is_leaf and left.winner == right.winner:
            return Region(r.lo, r.hi, r.depth, winner=left.winner, n_states=r.n_states)
        return Region(r.lo, r.hi, r.depth, r.winner, r.gap, r.n_states, r.split_dim, r.split_at, left, right)

    @staticmethod
    def _count(r: Region) -> Tuple[int, int]:
        """(leaves, leaves with a certified rule)"""
        if r.is_leaf:
            return 1, int(r.winner is not None)
        a = CompactCertifiedDecompiler._count(r.left)
        b = CompactCertifiedDecompiler._count(r.right)
        return a[0] + b[0], a[1] + b[1]

    def _leaf_for(self, x: np.ndarray) -> Region:
        r = self.tree
        while not r.is_leaf:
            r = r.left if x[r.split_dim] <= r.split_at else r.right
        return r

    def decided(self, X) -> np.ndarray:
        """True for each state answered by a certified rule (not the formula)."""
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._leaf_for(x).winner is not None for x in X], dtype=bool)

    # -- code -------------------------------------------------------------------------
    def exact_code(self, func_name: str = "decompiled_policy") -> str:
        """The exact formula alone, folded with the tighter bounds."""
        return generate_code(self.folded, None, func_name)

    def _action(self, a: int) -> str:
        return f"{a}  # {self.action_names[a]}" if self.action_names else str(a)

    def _tree_lines(self, r: Region, indent: str) -> List[str]:
        if r.is_leaf:
            if r.winner is not None:
                return [f"{indent}return {self._action(r.winner)}"]
            return [f"{indent}return exact_policy(obs)"]
        f = self.feature_names[r.split_dim]
        return ([f"{indent}if {f} <= {r.split_at!r}:"] + self._tree_lines(r.left, indent + "    ")
                + [f"{indent}else:"] + self._tree_lines(r.right, indent + "    "))

    def code(self, func_name: str = "decompiled_policy") -> str:
        if self.tree is None:
            raise RuntimeError("Call fit() first.")
        n_leaves, n_rules = self._count(self.tree)
        if n_rules == 0:
            return self.exact_code(func_name)
        lines = [
            f"def {func_name}(obs):",
            '    """',
            f"    Certified rules: in {n_rules} region(s) the network is proven to",
            "    always choose the returned action. Elsewhere, exact_policy (the",
            "    network's exact formula) decides. Exact on the whole input box.",
            '    """',
            f"    {', '.join(self.feature_names)}{',' if len(self.feature_names) == 1 else ''} = obs",
        ]
        lines += self._tree_lines(self.tree, "    ")
        return self.exact_code("exact_policy") + "\n\n" + "\n".join(lines) + "\n"

    def compiled_fn(self, rules: bool = True):
        if rules:
            return compile_code(self.code())
        return compile_code(self.exact_code())

    def summary(self) -> Dict[str, object]:
        n_leaves, n_rules = self._count(self.tree)
        ibp = count_status(statuses_from_bounds(interval_bounds(self.layers, *self.input_bounds)))
        return {"regions": n_leaves, "certified_rules": n_rules,
                "decided_by_rule_pct_reference": round(100.0 * float(self.decided(self.reference).mean()), 2),
                "exact_formula_ast_nodes": count_ast_nodes(self.exact_code()),
                "neurons_interval_bounds": ibp, "neurons_linear_bounds": count_status(self.status),
                "margin": self.margin, "history": list(self.history)}
