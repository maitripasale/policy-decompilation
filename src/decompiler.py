import ast
import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree
from typing import Dict, Any, Tuple, Optional, Callable

# Shared default so demo, CLI, web server and verification build the same tree.
DEFAULT_CCP_ALPHA = 0.001

class PolicyDecompiler:
    """
    Domain-agnostic decompiler.
    Takes state-action trajectories from ANY neural policy and reverse-engineers
    a minimal, readable Python if/else program (with AST node count).
    """
    def __init__(self, feature_names: Optional[list] = None):
        self.feature_names = feature_names
        self.tree_model: Optional[DecisionTreeClassifier] = None
        self.python_code: Optional[str] = None
        self.compiled_fn: Optional[Callable] = None
        self.ast_node_count: int = 0

    def fit(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        max_depth: Optional[int] = 4,
        min_samples_leaf: int = 5,
        ccp_alpha: float = DEFAULT_CCP_ALPHA
    ) -> Dict[str, Any]:
        obs_dim = observations.shape[1]
        if self.feature_names is None:
            self.feature_names = [f"s{i}" for i in range(obs_dim)]

        # Fit decision tree to extract discrete partitioning
        clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            random_state=42
        )
        clf.fit(observations, actions)
        self.tree_model = clf

        # Synthesize Python source code and AST
        self.python_code = self._tree_to_python_code(clf, self.feature_names)
        self.ast_node_count = self._count_ast_nodes(self.python_code)

        # Compile into an executable function
        namespace = {}
        exec(self.python_code, namespace)
        self.compiled_fn = namespace["decompiled_policy"]

        train_acc = float(np.mean(clf.predict(observations) == actions))

        return {
            "train_action_agreement": train_acc,
            "max_depth": clf.get_depth(),
            "n_leaves": clf.get_n_leaves(),
            "ast_node_count": self.ast_node_count,
            "code": self.python_code
        }

    def _tree_to_python_code(self, tree: DecisionTreeClassifier, feature_names: list) -> str:
        t = tree.tree_
        feature_name = [
            feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in t.feature
        ]

        lines = [
            "def decompiled_policy(obs):",
            "    \"\"\"",
            "    Decompiled policy program extracted from neural policy weights.",
            "    \"\"\""
        ]

        # Unpack state vector generically
        unpack_vars = ", ".join(feature_names)
        lines.append(f"    {unpack_vars} = obs")

        def recurse(node: int, depth: int):
            indent = "    " * depth
            if t.feature[node] != _tree.TREE_UNDEFINED:
                name = feature_name[node]
                threshold = round(float(t.threshold[node]), 5)
                lines.append(f"{indent}if {name} <= {threshold}:")
                recurse(t.children_left[node], depth + 1)
                lines.append(f"{indent}else:")
                recurse(t.children_right[node], depth + 1)
            else:
                action = int(np.argmax(t.value[node]))
                lines.append(f"{indent}return {action}")

        recurse(0, 1)
        return "\n".join(lines)

    def _count_ast_nodes(self, code_str: str) -> int:
        parsed = ast.parse(code_str)
        count = sum(1 for _ in ast.walk(parsed))
        return count

    def save_code(self, save_path: str = "artifacts/decompiled_policy.py"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(self.python_code)
        print(f"[OK] Saved decompiled code ({self.ast_node_count} AST nodes) to: {save_path}")

    def predict(self, obs: np.ndarray) -> int:
        if self.compiled_fn is None:
            raise RuntimeError("Decompiler has not been fitted yet.")
        return self.compiled_fn(obs)

if __name__ == "__main__":
    import gymnasium as gym
    import torch
    from policy import InterpretablePolicy
    from tracer import ActivationTracer

    policy = InterpretablePolicy()
    policy.load_state_dict(torch.load("models/trained_policy.pt", weights_only=True))

    env = gym.make("CartPole-v1")
    tracer = ActivationTracer(policy)
    traces = tracer.collect_trajectories(env, num_episodes=30)
    env.close()

    decompiler = PolicyDecompiler(feature_names=["x", "v", "theta", "omega"])
    result = decompiler.fit(traces["obs"], traces["actions"], max_depth=4)
    decompiler.save_code("artifacts/decompiled_policy.py")

    print("\n--- DECOMPILED PYTHON CODE ---")
    print(result["code"])
    print("------------------------------")
    print(f"Action Agreement on Training Rollouts: {result['train_action_agreement']*100:.2f}%")
    print(f"AST Node Count: {result['ast_node_count']}")
