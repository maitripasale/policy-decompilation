import torch
import torch.nn as nn
from typing import Dict, Tuple

class InterpretablePolicy(nn.Module):
    """
    A minimal, fully traceable MLP policy designed for mechanistic decompilation.
    Uses ReLU activations so each neuron corresponds to an exact half-space partition.
    """
    def __init__(self, obs_dim: int = 4, hidden_dims: Tuple[int, ...] = (16, 8), act_dim: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dims = hidden_dims
        self.act_dim = act_dim

        # Layer 1
        self.fc1 = nn.Linear(obs_dim, hidden_dims[0])
        self.relu1 = nn.ReLU()

        # Layer 2
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.relu2 = nn.ReLU()

        # Output layer
        self.out = nn.Linear(hidden_dims[1], act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.relu1(self.fc1(x))
        h2 = self.relu2(self.fc2(h1))
        logits = self.out(h2)
        return logits

    def forward_with_activations(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns logits along with exact hidden activation tensors for trajectory logging.
        """
        pre_h1 = self.fc1(x)
        h1 = self.relu1(pre_h1)

        pre_h2 = self.fc2(h1)
        h2 = self.relu2(pre_h2)

        logits = self.out(h2)

        activations = {
            "pre_h1": pre_h1,
            "h1": h1,
            "pre_h2": pre_h2,
            "h2": h2,
            "logits": logits
        }
        return logits, activations

    def get_action(self, obs, deterministic: bool = True) -> int:
        with torch.no_grad():
            if not isinstance(obs, torch.Tensor):
                obs = torch.as_tensor(obs, dtype=torch.float32)
            if obs.ndim == 1:
                obs = obs.unsqueeze(0)
            logits = self.forward(obs)
            if deterministic:
                action = torch.argmax(logits, dim=-1).item()
            else:
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
            return action
