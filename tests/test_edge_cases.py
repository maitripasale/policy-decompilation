import pytest
import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from policy import InterpretablePolicy
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler
from tracer import ActivationTracer

class TestEdgeCases:
    def test_extreme_out_of_distribution_values(self):
        # Extreme input values (very large floats, negative infinity approximations)
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        extreme_obs = np.array([
            [1e6, -1e6, 1e6, -1e6],
            [-1e8, 0.0, 1e8, -1e8],
            [0.0, 0.0, 0.0, 0.0]
        ], dtype=np.float32)

        # Policy forward check
        for obs in extreme_obs:
            action = policy.get_action(obs)
            assert action in [0, 1]

        # Decompiler and Recompiler check with extreme inputs
        X = np.random.randn(100, 4)
        y = (X[:, 2] > 0).astype(int)
        decompiler = PolicyDecompiler()
        decompiler.fit(X, y, max_depth=2)

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=4, num_actions=2)

        for obs in extreme_obs:
            code_act = decompiler.predict(obs)
            net_act = net.get_action(obs)
            assert code_act == net_act

    def test_seed_reproducibility(self):
        # Deterministic policy must produce identical outputs on repeated calls
        policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        obs = np.array([0.05, -0.12, 0.03, 0.08])
        a1 = policy.get_action(obs, deterministic=True)
        a2 = policy.get_action(obs, deterministic=True)
        assert a1 == a2

    def test_multi_domain_structure_mountain_car(self):
        # MountainCar-v0 domain structure: 2 continuous observations, 3 discrete actions
        policy = InterpretablePolicy(obs_dim=2, hidden_dims=(16, 8), act_dim=3)
        obs = np.array([-0.5, 0.02])
        action = policy.get_action(obs, deterministic=True)
        assert action in [0, 1, 2]

        # Decompile on MountainCar synthetic trace
        np.random.seed(42)
        X = np.random.uniform(-1.2, 0.6, size=(150, 2))
        y = np.random.randint(0, 3, size=150)
        decompiler = PolicyDecompiler(feature_names=["position", "velocity"])
        res = decompiler.fit(X, y, max_depth=3)

        assert "position" in res["code"]
        assert "velocity" in res["code"]

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=2, num_actions=3)
        assert [decompiler.predict(x) for x in X] == [net.get_action(x) for x in X]
