import torch
import torch.nn as nn
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree
from typing import Dict, List, Tuple

class HandwiredTreeNetwork(nn.Module):
    """
    A neural network whose weights and biases are algebraically compiled (Handwired)
    from an extracted decision tree / if-else program.
    Zero training involved: weights are exact mathematical translations of decision hyperplanes.
    """
    def __init__(self, tree: DecisionTreeClassifier, obs_dim: int, num_actions: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.tree = tree.tree_

        # 1. Collect all unique splits: (feature_idx, threshold)
        self.splits = []
        split_map = {}
        for node in range(self.tree.node_count):
            if self.tree.feature[node] != _tree.TREE_UNDEFINED:
                feat = self.tree.feature[node]
                th = float(self.tree.threshold[node])
                key = (feat, th)
                if key not in split_map:
                    split_map[key] = len(self.splits)
                    self.splits.append(key)

        self.num_splits = len(self.splits)

        # 2. Collect all leaves and their condition paths
        self.leaves = []
        def traverse(node: int, path: List[Tuple[int, bool]]):
            if self.tree.feature[node] != _tree.TREE_UNDEFINED:
                split_idx = split_map[(self.tree.feature[node], float(self.tree.threshold[node]))]
                # Left branch: feature <= threshold (True)
                traverse(self.tree.children_left[node], path + [(split_idx, True)])
                # Right branch: feature > threshold (False)
                traverse(self.tree.children_right[node], path + [(split_idx, False)])
            else:
                action = int(np.argmax(self.tree.value[node]))
                self.leaves.append({
                    "path": path,
                    "depth": len(path),
                    "action": action
                })

        traverse(0, [])
        self.num_leaves = len(self.leaves)

        # Layer 1: Split Indicators
        # W1: (num_splits, obs_dim), b1: (num_splits,)
        # pre_split = threshold - x_feat
        W1 = torch.zeros(self.num_splits, obs_dim)
        b1 = torch.zeros(self.num_splits)
        for i, (feat, th) in enumerate(self.splits):
            W1[i, feat] = -1.0
            b1[i] = th

        self.fc_splits = nn.Linear(obs_dim, self.num_splits)
        self.fc_splits.weight = nn.Parameter(W1, requires_grad=False)
        self.fc_splits.bias = nn.Parameter(b1, requires_grad=False)

        # Layer 2: Leaf Conjunctions (AND gates)
        # If left branch: I_k = (x_feat <= threshold)
        # If right branch: (1 - I_k) = (x_feat > threshold)
        W2 = torch.zeros(self.num_leaves, self.num_splits)
        b2 = torch.zeros(self.num_leaves)
        for j, leaf in enumerate(self.leaves):
            d_j = leaf["depth"]
            bias_offset = -(d_j - 0.5)
            for split_idx, is_left in leaf["path"]:
                if is_left:
                    W2[j, split_idx] += 1.0
                else:
                    W2[j, split_idx] -= 1.0
                    bias_offset += 1.0
            b2[j] = bias_offset

        self.fc_leaves = nn.Linear(self.num_splits, self.num_leaves)
        self.fc_leaves.weight = nn.Parameter(W2, requires_grad=False)
        self.fc_leaves.bias = nn.Parameter(b2, requires_grad=False)

        # Layer 3: Action Logits
        W3 = torch.zeros(num_actions, self.num_leaves)
        for j, leaf in enumerate(self.leaves):
            action = leaf["action"]
            W3[action, j] = 1.0

        self.fc_out = nn.Linear(self.num_leaves, num_actions, bias=False)
        self.fc_out.weight = nn.Parameter(W3, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)

        # Split indicators: 1.0 if x_feat <= threshold, 0.0 otherwise
        pre_splits = self.fc_splits(x)
        indicators = (pre_splits >= 0.0).float()

        # Leaf activation via ReLU
        pre_leaves = self.fc_leaves(indicators)
        leaves = torch.relu(pre_leaves)

        # Output logits
        logits = self.fc_out(leaves)
        return logits

    def get_action(self, obs: np.ndarray, deterministic: bool = True) -> int:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32)
            logits = self.forward(x)
            return torch.argmax(logits, dim=-1).item()

class PolicyRecompiler:
    """
    Recompiles a fitted PolicyDecompiler back into a Handwired neural network.
    """
    def __init__(self, decompiler):
        self.decompiler = decompiler
        if decompiler.tree_model is None:
            raise RuntimeError("Decompiler must be fitted before recompilation.")

    def recompile(self, obs_dim: int, num_actions: int = 2) -> HandwiredTreeNetwork:
        net = HandwiredTreeNetwork(
            tree=self.decompiler.tree_model,
            obs_dim=obs_dim,
            num_actions=num_actions
        )
        return net
