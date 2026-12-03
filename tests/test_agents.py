import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agents import MLPPolicy, export_sb3, load_policy, save_policy  # noqa: E402
from policy import InterpretablePolicy  # noqa: E402


@pytest.mark.parametrize("algo,env_id", [("dqn", "MountainCar-v0"), ("ppo", "CartPole-v1"),
                                         ("dqn", "Acrobot-v1")])
def test_sb3_export_matches_sb3_actions(algo, env_id):
    from stable_baselines3 import DQN, PPO
    kwargs = {"net_arch": [8, 6], "activation_fn": nn.ReLU}
    if algo == "dqn":
        model = DQN("MlpPolicy", env_id, policy_kwargs=kwargs, seed=0, learning_starts=0)
    else:
        model = PPO("MlpPolicy", env_id, policy_kwargs={"net_arch": {"pi": [8, 6], "vf": [8]},
                                                         "activation_fn": nn.ReLU}, seed=0)
    pol = export_sb3(model)
    obs_space = model.observation_space
    rng = np.random.default_rng(0)
    lo = np.maximum(obs_space.low, -5)
    hi = np.minimum(obs_space.high, 5)
    X = rng.uniform(lo, hi, size=(300, obs_space.shape[0])).astype(np.float32)
    sb3_actions, _ = model.predict(X, deterministic=True)
    ours = np.array([pol.get_action(x) for x in X])
    assert np.array_equal(sb3_actions, ours)


def test_sb3_export_rejects_tanh():
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", "CartPole-v1", policy_kwargs={"net_arch": [4], "activation_fn": nn.Tanh})
    with pytest.raises(ValueError, match="ReLU"):
        export_sb3(model)


def test_save_load_roundtrip(tmp_path):
    pol = MLPPolicy(3, (5, 4, 2), 3)
    path = str(tmp_path / "p.pt")
    save_policy(pol, path, "Fake-v0", {"version": torch.__version__, "nested": {"a": np.float32(1.5)}})
    loaded, info = load_policy(path, obs_dim=3, act_dim=3)
    x = torch.randn(10, 3)
    assert torch.equal(pol(x), loaded(x))
    assert info["env_id"] == "Fake-v0" and info["hidden_dims"] == [5, 4, 2]


def test_legacy_checkpoint_loads(tmp_path):
    old = InterpretablePolicy(4, (16, 8), 2)
    path = str(tmp_path / "legacy.pt")
    torch.save(old.state_dict(), path)
    new, info = load_policy(path, obs_dim=4, act_dim=2)
    x = torch.randn(20, 4)
    assert torch.allclose(old(x), new(x)) and info["meta"]["legacy"]


def test_load_rejects_wrong_env_shape(tmp_path):
    path = str(tmp_path / "p.pt")
    save_policy(MLPPolicy(4, (8,), 2), path, "CartPole-v1")
    with pytest.raises(ValueError):
        load_policy(path, obs_dim=2, act_dim=3)


def test_input_rescaling_folds_exactly():
    from agents import fold_input_affine, unit_box_affine
    torch.manual_seed(0)
    pol = MLPPolicy(2, (16, 16), 3)
    scale, shift = unit_box_affine([-1.2, -0.07], [0.6, 0.07])
    X = np.random.default_rng(0).uniform([-1.2, -0.07], [0.6, 0.07], size=(2000, 2))
    with torch.no_grad():
        on_scaled = pol(torch.as_tensor(X * scale + shift, dtype=torch.float32)).argmax(1)
    fold_input_affine(pol, scale, shift)
    with torch.no_grad():
        logits = pol(torch.as_tensor(X, dtype=torch.float32))
    s = torch.sort(logits, dim=1).values
    clear = (s[:, -1] - s[:, -2]) > 1e-4
    assert torch.equal(logits.argmax(1)[clear], on_scaled[clear])


def test_unit_box_affine_rejects_unbounded():
    from agents import unit_box_affine
    with pytest.raises(ValueError):
        unit_box_affine([-np.inf, 0], [1, 1])


def test_activations_exposed_per_layer():
    pol = MLPPolicy(4, (6, 5, 3), 2)
    logits, acts = pol.forward_with_activations(torch.randn(7, 4))
    assert [acts[f"h{i}"].shape[1] for i in (1, 2, 3)] == [6, 5, 3]
    assert torch.equal(acts["logits"], logits)
