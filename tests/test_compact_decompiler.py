import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compact_decompiler import (CompactCertifiedDecompiler, count_status, linear_bounds,  # noqa: E402
                                logit_gap_upper, statuses_from_bounds)
from exact_decompiler import (ALWAYS_ON, DEAD, extract_linear_layers, forward_preactivations,  # noqa: E402
                              interval_bounds)


def make_mlp(obs_dim, hidden, act_dim, seed):
    torch.manual_seed(seed)
    layers, d = [], obs_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, act_dim))
    return nn.Sequential(*layers).eval()


def sample_box(lo, hi, n, seed=0):
    rng = np.random.default_rng(seed)
    return lo + (hi - lo) * rng.random((n, len(lo)))


NETS = [(2, (16, 16), 3, 0), (4, (16, 8), 2, 1), (4, (32, 32), 3, 2), (6, (32, 16, 8), 4, 3)]


@pytest.mark.parametrize("obs_dim,hidden,act_dim,seed", NETS)
def test_linear_bounds_are_sound_and_never_looser_than_intervals(obs_dim, hidden, act_dim, seed):
    layers = extract_linear_layers(make_mlp(obs_dim, hidden, act_dim, seed))
    lo, hi = -np.ones(obs_dim), np.ones(obs_dim)
    lin, ibp = linear_bounds(layers, lo, hi), interval_bounds(layers, lo, hi)
    pres, _ = forward_preactivations(layers, sample_box(lo, hi, 20000, seed))
    for (l, h), (il, ih), z in zip(lin, ibp, pres):
        assert np.all(z >= l - 1e-9) and np.all(z <= h + 1e-9)       # sound
        assert np.all(l >= il - 1e-12) and np.all(h <= ih + 1e-12)   # never looser


def test_linear_bounds_fold_at_least_as_many_neurons():
    layers = extract_linear_layers(make_mlp(4, (32, 32), 3, 5))
    lo, hi = -np.ones(4), np.ones(4)
    lin = count_status(statuses_from_bounds(linear_bounds(layers, lo, hi)))
    ibp = count_status(statuses_from_bounds(interval_bounds(layers, lo, hi)))
    assert lin[DEAD] + lin[ALWAYS_ON] >= ibp[DEAD] + ibp[ALWAYS_ON]


@pytest.mark.parametrize("obs_dim,hidden,act_dim,seed", NETS)
def test_logit_gap_bounds_are_sound(obs_dim, hidden, act_dim, seed):
    layers = extract_linear_layers(make_mlp(obs_dim, hidden, act_dim, seed))
    lo, hi = -0.3 * np.ones(obs_dim), 0.2 * np.ones(obs_dim)
    U = logit_gap_upper(layers, linear_bounds(layers, lo, hi), lo, hi)
    _, logits = forward_preactivations(layers, sample_box(lo, hi, 20000, seed))
    for a in range(act_dim):
        for b in range(act_dim):
            if a != b:
                assert np.all(logits[:, b] - logits[:, a] <= U[a, b] + 1e-9)


@pytest.mark.parametrize("obs_dim,hidden,act_dim,seed", NETS)
def test_rules_program_matches_network_on_whole_box(obs_dim, hidden, act_dim, seed):
    net = make_mlp(obs_dim, hidden, act_dim, seed)
    layers = extract_linear_layers(net)
    lo, hi = -np.ones(obs_dim), np.ones(obs_dim)
    X = sample_box(0.5 * lo, 0.5 * hi, 400, seed + 10)   # states only guide splitting
    dec = CompactCertifiedDecompiler(net).fit(X, (lo, hi), max_splits=40)
    P = sample_box(lo, hi, 5000, seed + 20)
    target = np.argmax(forward_preactivations(layers, P)[1], axis=1)
    for fn in (dec.compiled_fn(rules=True), dec.compiled_fn(rules=False)):
        assert np.array_equal(np.array([fn(x) for x in P]), target)


def test_every_rule_region_really_is_constant():
    net = make_mlp(2, (16, 16), 3, 0)
    layers = extract_linear_layers(net)
    lo, hi = -np.ones(2), np.ones(2)
    dec = CompactCertifiedDecompiler(net).fit(sample_box(lo, hi, 500, 1), (lo, hi), max_splits=60)
    rules = []

    def walk(r):
        if r.is_leaf:
            if r.winner is not None:
                rules.append(r)
        else:
            walk(r.left)
            walk(r.right)
    walk(dec.tree)
    assert rules, "expected at least one certified rule on this network"
    for i, r in enumerate(rules):
        P = sample_box(r.lo, r.hi, 2000, i)
        acts = np.argmax(forward_preactivations(layers, P)[1], axis=1)
        assert np.all(acts == r.winner)


def test_decided_matches_rule_leaves_and_code_mentions_exact_fallback():
    net = make_mlp(2, (16, 16), 3, 0)
    lo, hi = -np.ones(2), np.ones(2)
    X = sample_box(lo, hi, 500, 2)
    dec = CompactCertifiedDecompiler(net, ["x", "y"], ["left", "stay", "right"]).fit(X, (lo, hi), max_splits=60)
    d = dec.decided(X)
    assert d.dtype == bool and 0.0 < d.mean() <= 1.0
    code = dec.code()
    assert "def exact_policy(obs):" in code and "return exact_policy(obs)" in code
    assert "# left" in code or "# stay" in code or "# right" in code


def test_reference_states_outside_box_are_rejected():
    net = make_mlp(2, (8,), 2, 0)
    with pytest.raises(ValueError):
        CompactCertifiedDecompiler(net).fit(np.array([[2.0, 0.0]]), (-np.ones(2), np.ones(2)))


@pytest.mark.parametrize("obs_dim,hidden,act_dim,seed", NETS)
def test_tight_formula_is_never_longer_than_interval_folding(obs_dim, hidden, act_dim, seed):
    from exact_decompiler import ExactReLUDecompiler, count_ast_nodes
    net = make_mlp(obs_dim, hidden, act_dim, seed)
    lo, hi = -0.5 * np.ones(obs_dim), 0.5 * np.ones(obs_dim)
    X = sample_box(lo, hi, 200, seed)
    old = ExactReLUDecompiler(net).fit(X, (lo, hi)).code()
    new = CompactCertifiedDecompiler(net).fit(X, (lo, hi), max_splits=0).exact_code()
    assert count_ast_nodes(new) <= count_ast_nodes(old)
