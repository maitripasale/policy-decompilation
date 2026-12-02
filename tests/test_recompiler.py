import pytest
import numpy as np
import torch
import sys
import os
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler, HandwiredTreeNetwork

class TestRecompiler:
    def test_exact_agreement_with_tree(self):
        np.random.seed(42)
        X = np.random.randn(500, 4)
        y = (X[:, 2] + 0.1 * X[:, 3] > 0).astype(int)

        decompiler = PolicyDecompiler(feature_names=["x0", "x1", "x2", "x3"])
        decompiler.fit(X, y, max_depth=3)

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=4, num_actions=2)

        # Check all test points match 100%
        code_preds = [decompiler.predict(x) for x in X]
        net_preds = [net.get_action(x) for x in X]
        assert code_preds == net_preds

    def test_exact_threshold_boundary_behavior(self):
        # Edge case: Points positioned precisely at the split threshold
        clf = DecisionTreeClassifier(max_depth=1)
        X = np.array([[-1.0], [1.0]])
        y = np.array([0, 1])
        clf.fit(X, y)

        threshold = float(clf.tree_.threshold[0])
        decompiler = PolicyDecompiler(feature_names=["x"])
        decompiler.tree_model = clf
        decompiler.python_code = decompiler._tree_to_python_code(clf, ["x"])
        namespace = {}
        exec(decompiler.python_code, namespace)
        decompiler.compiled_fn = namespace["decompiled_policy"]

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=1, num_actions=2)

        # Test exactly at threshold, slightly below, and slightly above
        test_points = np.array([
            [threshold],
            [threshold - 1e-6],
            [threshold + 1e-6],
            [threshold - 100.0],
            [threshold + 100.0]
        ])

        for pt in test_points:
            code_act = decompiler.predict(pt)
            net_act = net.get_action(pt)
            assert code_act == net_act, f"Mismatch at point {pt}: code={code_act}, net={net_act}"

    def test_weights_are_frozen(self):
        # Handwired network must have zero trainable parameters
        np.random.seed(42)
        X = np.random.randn(50, 4)
        y = np.random.randint(0, 2, size=50)

        decompiler = PolicyDecompiler()
        decompiler.fit(X, y, max_depth=2)

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=4, num_actions=2)

        for param in net.parameters():
            assert not param.requires_grad

    def test_multiclass_handwired_network(self):
        # Edge case: 3 or 4 discrete actions (e.g. MountainCar=3, LunarLander=4)
        np.random.seed(42)
        X = np.random.randn(200, 3)
        y = np.random.randint(0, 3, size=200)

        decompiler = PolicyDecompiler()
        decompiler.fit(X, y, max_depth=3)

        recompiler = PolicyRecompiler(decompiler)
        net = recompiler.recompile(obs_dim=3, num_actions=3)

        code_preds = [decompiler.predict(x) for x in X]
        net_preds = [net.get_action(x) for x in X]
        assert code_preds == net_preds
