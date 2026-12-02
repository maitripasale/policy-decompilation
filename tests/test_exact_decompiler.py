import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exact_decompiler import (ALWAYS_ON, DEAD, SWITCHING, ExactReLUDecompiler,
                              extract_linear_layers, forward_preactivations,
                              interval_bounds)


def make_mlp(obs_dim, hidden, act_dim, seed):
    torch.manual_seed(seed)
    layers, d = [], obs_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, act_dim))
    return nn.Sequential(*layers).eval()


def reference_actions(net, X):
    """argmax of the float64 forward pass (first index on ties)."""
    _, logits = forward_preactivations(extract_linear_layers(net), X)
    return np.argmax(logits, axis=1), logits


def clear_margin(logits, eps=1e-9):
    s = np.sort(logits, axis=1)
    return (s[:, -1] - s[:, -2]) > eps


@pytest.mark.parametrize("obs_dim,hidden,act_dim,seed", [
    (4, (16, 8), 2, 0),
    (4, (16, 8), 3, 1),
    (6, (32, 16, 8), 4, 2),
    (2, (5,), 2, 3),
])
def test_certified_program_is_exact_on_whole_box(obs_dim, hidden, act_dim, seed):
    net = make_mlp(obs_dim, hidden, act_dim, seed)
    rng = np.random.default_rng(seed)
    lo, hi = -np.ones(obs_dim), np.ones(obs_dim)
    ref = rng.uniform(lo, hi, size=(200, obs_dim))
    dec = ExactReLUDecompiler(net).fit(ref, input_bounds=(lo, hi))

    # Fresh points anywhere in the box, not just the reference states.
    X = rng.uniform(lo, hi, size=(3000, obs_dim))
    want, logits = reference_actions(net, X)
    keep = clear_margin(logits)
    fn = dec.compiled_fn()
    got = np.array([fn(x) for x in X])
    assert np.array_equal(got[keep], want[keep])


def test_empirical_program_is_exact_on_reference_states():
    net = make_mlp(4, (16, 8), 2, 5)
    X = np.random.default_rng(5).normal(size=(2000, 4))
    dec = ExactReLUDecompiler(net).fit(X)
    want, logits = reference_actions(net, X)
    keep = clear_margin(logits)
    got = np.array([dec.compiled_fn()(x) for x in X])
    assert np.array_equal(got[keep], want[keep])


def test_recompiled_network_matches_program():
    net = make_mlp(4, (16, 8), 3, 6)
    X = np.random.default_rng(6).normal(size=(500, 4))
    dec = ExactReLUDecompiler(net).fit(X)
    fn, rebuilt = dec.compiled_fn(), dec.recompile()
    assert all(fn(x) == rebuilt.get_action(x) for x in X)
    assert not any(p.requires_grad for p in rebuilt.parameters())


def test_interval_bounds_are_sound():
    net = make_mlp(5, (12, 7), 2, 7)
    layers = extract_linear_layers(net)
    lo, hi = -2 * np.ones(5), np.array([1, 2, 3, 0.5, 2.0])
    bounds = interval_bounds(layers, lo, hi)
    X = np.random.default_rng(7).uniform(lo, hi, size=(5000, 5))
    pres, _ = forward_preactivations(layers, X)
    for z, (z_lo, z_hi) in zip(pres, bounds):
        assert np.all(z >= z_lo - 1e-9) and np.all(z <= z_hi + 1e-9)


def test_dead_and_always_on_neurons_are_folded_away():
    net = make_mlp(3, (4,), 2, 8)
    with torch.no_grad():
        net[0].weight[0].zero_(); net[0].bias[0] = -5.0   # dead
        net[0].weight[1].zero_(); net[0].bias[1] = 5.0    # always on (constant)
    X = np.random.default_rng(8).uniform(-3, 3, size=(300, 3))
    dec = ExactReLUDecompiler(net).fit(X, input_bounds=(-3 * np.ones(3), 3 * np.ones(3)))
    assert dec.base_status["L1_N0"] == DEAD
    assert dec.base_status["L1_N1"] == ALWAYS_ON
    code = dec.code()
    assert "L1_N0" not in code and "L1_N1" not in code


def test_neuron_switching_outside_reference_breaks_empirical_but_not_certified():
    # Reproduces the CartPole coverage failure: a neuron that is always ON in
    # the reference states but switches OFF elsewhere in the box.
    # logit0 = -relu(x), logit1 = 0.25: true action at x=-0.5 is 1, but
    # treating relu(x) as the line x gives logit0 = 0.5 -> action 0.
    net = make_mlp(1, (2,), 2, 9)
    with torch.no_grad():
        net[0].weight[:] = torch.tensor([[1.0], [-1.0]])
        net[0].bias[:] = torch.tensor([0.0, 0.0])
        net[2].weight[:] = torch.tensor([[-1.0, 0.0], [0.0, 0.0]])
        net[2].bias[:] = torch.tensor([0.0, 0.25])
    ref = np.linspace(0.1, 1.0, 50).reshape(-1, 1)       # only positive inputs seen
    emp = ExactReLUDecompiler(net).fit(ref)
    cert = ExactReLUDecompiler(net).fit(ref, input_bounds=([-1.0], [1.0]))
    assert emp.base_status["L1_N0"] == ALWAYS_ON
    assert cert.base_status["L1_N0"] == SWITCHING
    x = np.array([-0.5])
    want = int(np.argmax(net(torch.tensor([[-0.5]])).detach().numpy()))
    assert cert.compiled_fn()(x) == want
    assert emp.compiled_fn()(x) != want


def test_simplification_reduces_kept_neurons():
    net = make_mlp(4, (16, 8), 2, 10)
    X = np.random.default_rng(10).normal(size=(1000, 4))
    dec = ExactReLUDecompiler(net).fit(X)
    before = dec.folded.num_kept
    hist = dec.simplify_neurons(3)
    assert dec.folded.num_kept == before - len(hist)
    assert all(0.0 <= agree <= 1.0 for _, agree in hist)


def test_reference_outside_bounds_rejected():
    net = make_mlp(2, (4,), 2, 11)
    with pytest.raises(ValueError):
        ExactReLUDecompiler(net).fit(np.array([[5.0, 0.0]]), input_bounds=([-1, -1], [1, 1]))


def test_invalid_feature_names_rejected():
    net = make_mlp(2, (4,), 2, 12)
    with pytest.raises(ValueError):
        ExactReLUDecompiler(net, ["ok", "not valid"])
