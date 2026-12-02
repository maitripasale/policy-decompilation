import pytest
import numpy as np
import ast
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from decompiler import PolicyDecompiler

class TestDecompiler:
    def test_basic_fit_and_code_generation(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        # Ground truth rule: action = 1 if x0 + x1 > 0 else 0
        y = (X[:, 0] + X[:, 1] > 0).astype(int)

        decompiler = PolicyDecompiler(feature_names=["x0", "x1", "x2", "x3"])
        res = decompiler.fit(X, y, max_depth=3)

        assert res["ast_node_count"] > 0
        assert "def decompiled_policy" in res["code"]
        assert res["train_action_agreement"] > 0.80

        # Verify executable function
        preds = [decompiler.predict(x) for x in X]
        tree_preds = decompiler.tree_model.predict(X)
        assert np.array_equal(preds, tree_preds)

    def test_ast_validity(self):
        decompiler = PolicyDecompiler(feature_names=["a", "b"])
        X = np.array([[-1.0, 0.0], [1.0, 0.0]])
        y = np.array([0, 1])
        res = decompiler.fit(X, y, max_depth=2)

        # Must parse cleanly without syntax errors
        parsed = ast.parse(res["code"])
        assert isinstance(parsed, ast.Module)

    def test_edge_case_single_class(self):
        # Edge case: All actions in dataset are identical
        X = np.random.randn(20, 4)
        y = np.zeros(20, dtype=int)
        decompiler = PolicyDecompiler()
        res = decompiler.fit(X, y, max_depth=2)

        assert res["train_action_agreement"] == 1.0
        assert decompiler.predict(X[0]) == 0

    def test_edge_case_multiclass_actions(self):
        # Edge case: 4 discrete actions (e.g., LunarLander)
        np.random.seed(42)
        X = np.random.randn(200, 4)
        y = np.random.randint(0, 4, size=200)
        decompiler = PolicyDecompiler(feature_names=["f0", "f1", "f2", "f3"])
        res = decompiler.fit(X, y, max_depth=4)

        preds = [decompiler.predict(x) for x in X]
        tree_preds = decompiler.tree_model.predict(X)
        assert np.array_equal(preds, tree_preds)
