import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from policy import InterpretablePolicy

class TestPolicy:
    def test_default_architecture(self):
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        x = torch.randn(1, 4)
        logits = policy(x)
        assert logits.shape == (1, 2)

    def test_arbitrary_dimensions(self):
        # Edge case: non-CartPole dimensions (e.g., 8-dim obs, 4 actions for LunarLander)
        policy = InterpretablePolicy(obs_dim=8, hidden_dims=(32, 16), act_dim=4)
        x = torch.randn(10, 8)
        logits = policy(x)
        assert logits.shape == (10, 4)

    def test_forward_with_activations(self):
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        x = torch.randn(5, 4)
        logits, acts = policy.forward_with_activations(x)
        assert logits.shape == (5, 2)
        assert acts["h1"].shape == (5, 16)
        assert acts["h2"].shape == (5, 8)
        # All ReLU outputs must be >= 0
        assert (acts["h1"] >= 0).all()
        assert (acts["h2"] >= 0).all()

    def test_get_action_deterministic(self):
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        obs = np.array([0.1, -0.2, 0.05, 0.1], dtype=np.float32)
        action = policy.get_action(obs, deterministic=True)
        assert isinstance(action, int)
        assert action in [0, 1]

    def test_get_action_1d_and_2d(self):
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        obs_1d = np.array([0.0, 0.0, 0.0, 0.0])
        obs_2d = torch.zeros(1, 4)
        a1 = policy.get_action(obs_1d)
        a2 = policy.get_action(obs_2d)
        assert a1 == a2
