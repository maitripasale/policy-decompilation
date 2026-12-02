"""
Weight-based (mechanistic) decompiler for ReLU MLP policies.

Unlike `PolicyDecompiler` (which fits a decision tree to observed behaviour),
this module reads the network's weights directly and rewrites the network as
Python code. The rewrite is exact up to floating-point rounding:

    1. Every hidden neuron computes relu(w . input + b), so it is either OFF
       (output 0) or ON (output equals a linear function of its input).
    2. Over a reference set of states (the states the agent actually visits),
       each neuron is classified as
         - dead       : never ON   -> removed
         - always_on  : always ON  -> replaced by its linear expression
         - switching  : sometimes ON, sometimes OFF -> kept as relu(...)
    3. Removing dead neurons and substituting always-on neurons into the next
       layer gives a smaller network that computes the SAME function on every
       state where the classification holds. That smaller network is emitted
       as readable Python and can be recompiled back into a torch module.

Simplification (optional, measured, not assumed):
    - `simplify_neurons(k)` additionally linearises the k least important
      switching neurons (each one treated as dead or always-on, whichever
      changes fewer decisions on the reference states).
    - `digits` rounds every coefficient to that many significant figures.
Both trade exactness for shorter code; the benchmark reports the cost.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

DEAD, ALWAYS_ON, SWITCHING = "dead", "always_on", "switching"


# -----------------------------------------------------------------------------
# Weight extraction
# -----------------------------------------------------------------------------
def extract_linear_layers(policy: nn.Module) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns [(W, b), ...] for every nn.Linear in registration order, in float64.
    Assumes the architecture Linear -> ReLU -> ... -> Linear (an MLP whose
    hidden layers all use ReLU and whose last Linear produces action logits).
    """
    layers = []
    for m in policy.modules():
        if isinstance(m, nn.Linear):
            W = m.weight.detach().cpu().double().numpy()
            b = (m.bias.detach().cpu().double().numpy()
                 if m.bias is not None else np.zeros(W.shape[0]))
            layers.append((W, b))
    if len(layers) < 2:
        raise ValueError("Expected an MLP with at least one hidden layer.")
    for (W_prev, _), (W_next, _) in zip(layers, layers[1:]):
        if W_prev.shape[0] != W_next.shape[1]:
            raise ValueError("Linear layers are not chained; not a plain MLP.")
    return layers


def interval_bounds(layers, lower: np.ndarray, upper: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Interval bound propagation (sound): for an input box [lower, upper],
    returns (lo, hi) bounds on every hidden layer's pre-activations such that
    every input in the box produces pre-activations within those bounds.
    Exact for the first layer; conservative (possibly loose) for deeper ones.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if np.any(lo > hi):
        raise ValueError("lower bound exceeds upper bound")
    out = []
    for W, b in layers[:-1]:
        center, radius = (lo + hi) / 2.0, (hi - lo) / 2.0
        zc = W @ center + b
        zr = np.abs(W) @ radius
        z_lo, z_hi = zc - zr, zc + zr
        out.append((z_lo, z_hi))
        lo, hi = np.maximum(z_lo, 0.0), np.maximum(z_hi, 0.0)
    return out


def forward_preactivations(layers, X: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Plain numpy forward pass. Returns (hidden pre-activations per layer, logits)."""
    h = X.astype(np.float64)
    pres = []
    for W, b in layers[:-1]:
        z = h @ W.T + b
        pres.append(z)
        h = np.maximum(z, 0.0)
    W, b = layers[-1]
    return pres, h @ W.T + b


# -----------------------------------------------------------------------------
# Folded network representation
# -----------------------------------------------------------------------------
@dataclass
class FoldedNetwork:
    """
    Each kept hidden neuron and each output is an affine expression over
    "variables": the input features and earlier kept neurons.

    exprs[name] = (coef: Dict[var_name, float], const: float)
    """
    feature_names: List[str]
    kept: List[List[str]]                       # kept neuron names per hidden layer
    exprs: Dict[str, Tuple[Dict[str, float], float]]
    outputs: List[str]                          # output expression names (logits or score)
    binary_score: bool                          # True: single output = logit1 - logit0
    status: Dict[str, str] = field(default_factory=dict)  # original neuron -> status

    @property
    def num_kept(self) -> int:
        return sum(len(k) for k in self.kept)


def _add(acc: Dict[str, float], coef: Dict[str, float], scale: float):
    for k, v in coef.items():
        acc[k] = acc.get(k, 0.0) + scale * v


def fold_network(
    layers,
    feature_names: Sequence[str],
    status: Dict[str, str],
) -> FoldedNetwork:
    """
    Builds the folded network given a status for every hidden neuron
    (names "L{layer}_N{index}", layer starting at 1).
    """
    feature_names = list(feature_names)
    exprs: Dict[str, Tuple[Dict[str, float], float]] = {}
    kept: List[List[str]] = []

    # Expression of every hidden unit's *output* in terms of variables.
    # Input features are variables themselves.
    prev_out: List[Tuple[Dict[str, float], float]] = [({f: 1.0}, 0.0) for f in feature_names]

    for li, (W, b) in enumerate(layers[:-1], start=1):
        cur_out = []
        layer_kept = []
        for j in range(W.shape[0]):
            name = f"L{li}_N{j}"
            coef: Dict[str, float] = {}
            const = float(b[j])
            for i, (pc, pk) in enumerate(prev_out):
                w = float(W[j, i])
                if w == 0.0 or (not pc and pk == 0.0):
                    continue
                _add(coef, pc, w)
                const += w * pk
            st = status[name]
            if st == DEAD:
                cur_out.append(({}, 0.0))
            elif st == ALWAYS_ON:
                cur_out.append((coef, const))
            else:
                exprs[name] = (coef, const)
                layer_kept.append(name)
                cur_out.append(({name: 1.0}, 0.0))
        kept.append(layer_kept)
        prev_out = cur_out

    W, b = layers[-1]
    out_exprs = []
    for a in range(W.shape[0]):
        coef: Dict[str, float] = {}
        const = float(b[a])
        for i, (pc, pk) in enumerate(prev_out):
            w = float(W[a, i])
            if w == 0.0:
                continue
            _add(coef, pc, w)
            const += w * pk
        out_exprs.append((coef, const))

    if len(out_exprs) == 2:
        # argmax over 2 logits == (logit1 - logit0 > 0); ties go to action 0,
        # matching torch.argmax / np.argmax (first maximal index).
        c1, k1 = out_exprs[1]
        c0, k0 = out_exprs[0]
        coef = dict(c1)
        _add(coef, c0, -1.0)
        exprs["score"] = (coef, k1 - k0)
        outputs, binary = ["score"], True
    else:
        outputs = []
        for a, e in enumerate(out_exprs):
            exprs[f"logit_{a}"] = e
            outputs.append(f"logit_{a}")
        binary = False

    return FoldedNetwork(feature_names, kept, exprs, outputs, binary, dict(status))


# -----------------------------------------------------------------------------
# Code generation
# -----------------------------------------------------------------------------
def _fmt(x: float, digits: Optional[int]) -> str:
    if digits is None:
        return repr(float(x))
    return f"{float(x):.{digits}g}"


def _round(x: float, digits: Optional[int]) -> float:
    return float(_fmt(x, digits))


def _expr_to_str(coef, const, order, digits, drop_below=0.0) -> str:
    terms = []
    for var in order:
        if var not in coef:
            continue
        c = _round(coef[var], digits)
        if c == 0.0 or abs(c) < drop_below:
            continue
        terms.append((c, var))
    k = _round(const, digits)
    parts = []
    for c, var in terms:
        mag = _fmt(abs(c), digits)
        sign = "-" if c < 0 else "+"
        parts.append((sign, f"{mag}*{var}"))
    if k != 0.0 or not parts:
        parts.append(("-" if k < 0 else "+", _fmt(abs(k), digits)))
    s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sign, p in parts[1:]:
        s += f" {sign} {p}"
    return s


def generate_code(folded: FoldedNetwork, digits: Optional[int] = None,
                  func_name: str = "decompiled_policy") -> str:
    order = list(folded.feature_names) + [n for layer in folded.kept for n in layer]
    lines = [
        f"def {func_name}(obs):",
        '    """',
        "    Decompiled from the policy network's weights (ReLU folding).",
        f"    Kept neurons: {folded.num_kept}. "
        + ("Exact full-precision coefficients." if digits is None
           else f"Coefficients rounded to {digits} significant digits."),
        '    """',
        f"    {', '.join(folded.feature_names)}{',' if len(folded.feature_names) == 1 else ''} = obs",
    ]
    for li, layer in enumerate(folded.kept, start=1):
        if layer:
            lines.append(f"    # hidden layer {li}: {len(layer)} switching neuron(s)")
        for name in layer:
            coef, const = folded.exprs[name]
            lines.append(f"    {name} = max(0.0, {_expr_to_str(coef, const, order, digits)})")
    if folded.binary_score:
        coef, const = folded.exprs["score"]
        lines.append(f"    score = {_expr_to_str(coef, const, order, digits)}")
        lines.append("    return 1 if score > 0 else 0")
    else:
        names = []
        for out in folded.outputs:
            coef, const = folded.exprs[out]
            lines.append(f"    {out} = {_expr_to_str(coef, const, order, digits)}")
            names.append(out)
        lines.append(f"    scores = [{', '.join(names)}]")
        lines.append("    return scores.index(max(scores))")
    return "\n".join(lines) + "\n"


def compile_code(code: str, func_name: str = "decompiled_policy"):
    ns: Dict = {}
    exec(compile(code, "<decompiled>", "exec"), ns)
    return ns[func_name]


def count_ast_nodes(code: str) -> int:
    return sum(1 for _ in ast.walk(ast.parse(code)))


# -----------------------------------------------------------------------------
# Recompilation: folded program -> torch network (exact same arithmetic)
# -----------------------------------------------------------------------------
class FoldedPolicyNetwork(nn.Module):
    """
    A torch module that evaluates the folded program. Each kept neuron is a
    row of a weight matrix over [features, earlier kept neurons]; this is a
    ReLU network with skip connections. Weights are fixed (not trainable).
    """
    def __init__(self, folded: FoldedNetwork, digits: Optional[int] = None):
        super().__init__()
        self.folded = folded
        self.order: List[str] = list(folded.feature_names)
        self.layer_weights = nn.ParameterList()
        self.layer_biases = nn.ParameterList()
        for layer in folded.kept:
            W = torch.zeros(len(layer), len(self.order), dtype=torch.float64)
            b = torch.zeros(len(layer), dtype=torch.float64)
            for r, name in enumerate(layer):
                coef, const = folded.exprs[name]
                for c, var in enumerate(self.order):
                    if var in coef:
                        W[r, c] = _round(coef[var], digits)
                b[r] = _round(const, digits)
            self.layer_weights.append(nn.Parameter(W, requires_grad=False))
            self.layer_biases.append(nn.Parameter(b, requires_grad=False))
            self.order = self.order + layer
        Wo = torch.zeros(len(folded.outputs), len(self.order), dtype=torch.float64)
        bo = torch.zeros(len(folded.outputs), dtype=torch.float64)
        for r, out in enumerate(folded.outputs):
            coef, const = folded.exprs[out]
            for c, var in enumerate(self.order):
                if var in coef:
                    Wo[r, c] = _round(coef[var], digits)
            bo[r] = _round(const, digits)
        self.out_weight = nn.Parameter(Wo, requires_grad=False)
        self.out_bias = nn.Parameter(bo, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.double()
        if h.ndim == 1:
            h = h.unsqueeze(0)
        for W, b in zip(self.layer_weights, self.layer_biases):
            if W.shape[0] == 0:
                continue
            h = torch.cat([h, torch.relu(h @ W.T + b)], dim=1)
        return h @ self.out_weight.T + self.out_bias

    def get_action(self, obs, deterministic: bool = True) -> int:
        with torch.no_grad():
            out = self.forward(torch.as_tensor(np.asarray(obs), dtype=torch.float64))[0]
            if self.folded.binary_score:
                return 1 if out[0].item() > 0 else 0
            return int(torch.argmax(out).item())


# -----------------------------------------------------------------------------
# Decompiler
# -----------------------------------------------------------------------------
class ExactReLUDecompiler:
    """
    Usage:
        dec = ExactReLUDecompiler(policy, feature_names)
        dec.fit(reference_states)           # classify neurons, fold
        code = dec.code()                   # exact-on-reference program
        dec.simplify_neurons(k=3)           # optional, lossy
        fn = dec.compiled_fn()
    """
    def __init__(self, policy: nn.Module, feature_names: Optional[Sequence[str]] = None):
        self.layers = extract_linear_layers(policy)
        obs_dim = self.layers[0][0].shape[1]
        self.feature_names = list(feature_names) if feature_names else [f"s{i}" for i in range(obs_dim)]
        if len(self.feature_names) != obs_dim:
            raise ValueError(f"Got {len(self.feature_names)} feature names for {obs_dim} inputs.")
        for n in self.feature_names:
            if not n.isidentifier():
                raise ValueError(f"Feature name {n!r} is not a valid Python identifier.")
        self.reference: Optional[np.ndarray] = None
        self.input_bounds = None
        self.on_fraction: Dict[str, float] = {}
        self.base_status: Dict[str, str] = {}
        self.status: Dict[str, str] = {}
        self.linearised: List[str] = []
        self.folded: Optional[FoldedNetwork] = None

    # -- classification -------------------------------------------------------
    def fit(
        self,
        reference_states: np.ndarray,
        input_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
    ) -> "ExactReLUDecompiler":
        """
        reference_states: states used for statistics and simplification.
        input_bounds: (lower, upper) box. If given, neurons are folded only
            when PROVEN dead / always-on for every input in the box (interval
            bound propagation), so the program is exact on the whole box
            (certified mode). If None, statuses come from the reference
            states alone (empirical mode: smaller code, exact only where the
            reference states are representative).
        """
        X = np.asarray(reference_states, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("reference_states must be a non-empty (N, obs_dim) array.")
        self.reference = X
        self.input_bounds = None
        if input_bounds is not None:
            lo, hi = (np.asarray(v, dtype=np.float64) for v in input_bounds)
            if lo.shape != (X.shape[1],) or hi.shape != (X.shape[1],):
                raise ValueError("input_bounds must each have one value per input feature.")
            outside = np.any((X < lo) | (X > hi), axis=1)
            if outside.any():
                raise ValueError(f"{int(outside.sum())} reference states lie outside input_bounds.")
            self.input_bounds = (lo, hi)
            ibp = interval_bounds(self.layers, lo, hi)
        pres, _ = forward_preactivations(self.layers, X)
        self.on_fraction, self.base_status = {}, {}
        for li, z in enumerate(pres, start=1):
            on = (z > 0).mean(axis=0)
            for j, f in enumerate(on):
                name = f"L{li}_N{j}"
                self.on_fraction[name] = float(f)
                if input_bounds is None:
                    st = DEAD if f == 0.0 else ALWAYS_ON if f == 1.0 else SWITCHING
                else:
                    z_lo, z_hi = ibp[li - 1][0][j], ibp[li - 1][1][j]
                    st = DEAD if z_hi <= 0.0 else ALWAYS_ON if z_lo > 0.0 else SWITCHING
                self.base_status[name] = st
        self.status = dict(self.base_status)
        self.linearised = []
        self.folded = fold_network(self.layers, self.feature_names, self.status)
        return self

    def summary(self) -> Dict[str, object]:
        counts = {DEAD: 0, ALWAYS_ON: 0, SWITCHING: 0}
        for s in self.base_status.values():
            counts[s] += 1
        pres, _ = forward_preactivations(self.layers, self.reference)
        switching = [n for n, s in self.base_status.items() if s == SWITCHING]
        idx = {n: (int(n[1:n.index("_")]) - 1, int(n.split("N")[1])) for n in switching}
        if switching:
            pattern = np.stack([pres[l][:, j] > 0 for (l, j) in idx.values()], axis=1)
            n_regions = len(np.unique(pattern, axis=0))
        else:
            n_regions = 1
        return {
            "total_hidden_neurons": len(self.base_status),
            "dead": counts[DEAD],
            "always_on": counts[ALWAYS_ON],
            "switching": counts[SWITCHING],
            "kept_after_simplification": self.folded.num_kept,
            "linearised_by_simplification": list(self.linearised),
            "linear_regions_visited": int(n_regions),
            "reference_states": int(len(self.reference)),
            "mode": "certified_box" if self.input_bounds is not None else "empirical",
        }

    # -- simplification -------------------------------------------------------
    def _actions_with_status(self, status: Dict[str, str]) -> np.ndarray:
        net = FoldedPolicyNetwork(fold_network(self.layers, self.feature_names, status))
        with torch.no_grad():
            out = net(torch.as_tensor(self.reference, dtype=torch.float64)).numpy()
        if out.shape[1] == 1:
            return (out[:, 0] > 0).astype(np.int64)
        return np.argmax(out, axis=1)

    def simplify_neurons(self, k: int) -> List[Tuple[str, float]]:
        """
        Greedily linearises k switching neurons. At each step every remaining
        switching neuron is tried as dead and as always-on; the choice that
        keeps the most reference-state decisions identical to the original
        network is applied. Returns [(neuron, agreement_after_step), ...].
        """
        _, logits = forward_preactivations(self.layers, self.reference)
        target = np.argmax(logits, axis=1)
        history = []
        for _ in range(k):
            candidates = [n for n, s in self.status.items() if s == SWITCHING]
            if not candidates:
                break
            best = None
            for n in candidates:
                for repl in (DEAD, ALWAYS_ON):
                    trial = dict(self.status)
                    trial[n] = repl
                    agree = float(np.mean(self._actions_with_status(trial) == target))
                    if best is None or agree > best[0]:
                        best = (agree, n, repl)
            agree, n, repl = best
            self.status[n] = repl
            self.linearised.append(f"{n}->{repl}")
            history.append((n, agree))
        self.folded = fold_network(self.layers, self.feature_names, self.status)
        return history

    # -- outputs --------------------------------------------------------------
    def code(self, digits: Optional[int] = None) -> str:
        if self.folded is None:
            raise RuntimeError("Call fit() first.")
        return generate_code(self.folded, digits)

    def compiled_fn(self, digits: Optional[int] = None):
        return compile_code(self.code(digits))

    def recompile(self, digits: Optional[int] = None) -> FoldedPolicyNetwork:
        if self.folded is None:
            raise RuntimeError("Call fit() first.")
        return FoldedPolicyNetwork(self.folded, digits)
