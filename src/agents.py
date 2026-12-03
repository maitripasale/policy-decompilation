"""
Generic ReLU MLP policies, checkpoint format, and export from Stable-Baselines3.

Every checkpoint written by `save_policy` is a dict:
    {"format": "mlp-policy/v1", "state_dict", "obs_dim", "hidden_dims",
     "act_dim", "env_id", "meta": {training config, evaluation, versions}}
so a model file always says how it was produced.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

FORMAT = "mlp-policy/v1"


class MLPPolicy(nn.Module):
    """obs -> [Linear -> ReLU] * k -> Linear -> action scores (logits or Q-values)."""

    def __init__(self, obs_dim: int, hidden_dims: Sequence[int], act_dim: int):
        super().__init__()
        self.obs_dim, self.hidden_dims, self.act_dim = obs_dim, tuple(hidden_dims), act_dim
        layers, d = [], obs_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_with_activations(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        acts, h, li = {}, x, 0
        for m in self.net:
            h = m(h)
            if isinstance(m, nn.Linear) and li < len(self.hidden_dims):
                li += 1
                acts[f"pre_h{li}"] = h
            elif isinstance(m, nn.ReLU):
                acts[f"h{li}"] = h
        acts["logits"] = h
        return h, acts

    @torch.no_grad()
    def get_action(self, obs, deterministic: bool = True) -> int:
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        scores = self.forward(x)
        if deterministic:
            return int(torch.argmax(scores, dim=-1).item())
        return int(torch.distributions.Categorical(logits=scores).sample().item())


def save_policy(policy: MLPPolicy, path: str, env_id: str, meta: Optional[Dict] = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Plain JSON types only, so the file loads with weights_only=True.
    meta = json.loads(json.dumps(meta or {}, default=str))
    torch.save({
        "format": FORMAT,
        "state_dict": policy.state_dict(),
        "obs_dim": policy.obs_dim,
        "hidden_dims": list(policy.hidden_dims),
        "act_dim": policy.act_dim,
        "env_id": env_id,
        "meta": meta,
    }, path)


def load_policy(path: str, obs_dim: Optional[int] = None, act_dim: Optional[int] = None):
    """
    Loads an `mlp-policy/v1` checkpoint, or a legacy bare state_dict of the
    original 2-layer `InterpretablePolicy` (CartPole demo model).
    Returns (policy, info dict).
    """
    # TorchVersion (a str subclass) appears in checkpoints saved before metadata
    # was JSON-sanitised; allow-listing it keeps the safe weights-only loader.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(ckpt, dict) and ckpt.get("format") == FORMAT:
        pol = MLPPolicy(ckpt["obs_dim"], ckpt["hidden_dims"], ckpt["act_dim"])
        pol.load_state_dict(ckpt["state_dict"])
        info = {k: ckpt[k] for k in ("env_id", "hidden_dims", "meta")}
    else:
        # Legacy InterpretablePolicy: keys fc1.*, fc2.*, out.*
        W1, W2, Wo = ckpt["fc1.weight"], ckpt["fc2.weight"], ckpt["out.weight"]
        pol = MLPPolicy(W1.shape[1], (W1.shape[0], W2.shape[0]), Wo.shape[0])
        pol.load_state_dict({
            "net.0.weight": W1, "net.0.bias": ckpt["fc1.bias"],
            "net.2.weight": W2, "net.2.bias": ckpt["fc2.bias"],
            "net.4.weight": Wo, "net.4.bias": ckpt["out.bias"],
        })
        info = {"env_id": None, "hidden_dims": list(pol.hidden_dims), "meta": {"legacy": True}}
    if obs_dim is not None and pol.obs_dim != obs_dim:
        raise ValueError(f"{path}: policy expects {pol.obs_dim} inputs, environment has {obs_dim}")
    if act_dim is not None and pol.act_dim != act_dim:
        raise ValueError(f"{path}: policy has {pol.act_dim} actions, environment has {act_dim}")
    pol.eval()
    return pol, info


def fold_input_affine(policy: MLPPolicy, scale: np.ndarray, shift: np.ndarray) -> MLPPolicy:
    """
    The policy was trained on x' = scale * x + shift. Returns an equivalent
    policy on raw x by folding the map into the first layer:
        W x' + b = (W * scale) x + (W @ shift + b)
    Exact up to float rounding, so decompiled code uses raw physical units.
    """
    first = policy.net[0]
    s = torch.as_tensor(np.asarray(scale), dtype=torch.float64)
    t = torch.as_tensor(np.asarray(shift), dtype=torch.float64)
    W, b = first.weight.detach().double(), first.bias.detach().double()
    with torch.no_grad():
        first.weight.copy_((W * s).float())
        first.bias.copy_((W @ t + b).float())
    return policy


def unit_box_affine(low, high):
    """(scale, shift) mapping [low, high] onto [-1, 1] per feature."""
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    if np.any(~np.isfinite(low)) or np.any(~np.isfinite(high)) or np.any(high <= low):
        raise ValueError("unit-box scaling needs finite bounds with high > low")
    scale = 2.0 / (high - low)
    return scale, -1.0 - low * scale


def export_sb3(model, input_affine=None) -> MLPPolicy:
    """
    Copies the action-selecting network of a trained SB3 DQN or PPO model into
    an MLPPolicy. Requires ReLU activations and no shared feature layers.
    DQN: q_net.q_net (Q-values). PPO: mlp_extractor.policy_net + action_net (logits).
    """
    pol = model.policy
    if hasattr(pol, "q_net"):
        modules = list(pol.q_net.q_net)
    elif hasattr(pol, "mlp_extractor") and hasattr(pol, "action_net"):
        # For vector observations SB3's features extractor is a parameter-free
        # Flatten, so the action path is exactly policy_net followed by action_net.
        if any(True for _ in pol.features_extractor.parameters()):
            raise ValueError("Features extractors with parameters are not supported.")
        modules = list(pol.mlp_extractor.policy_net) + [pol.action_net]
    else:
        raise ValueError(f"Unsupported SB3 policy type: {type(pol).__name__}")

    linears = [m for m in modules if isinstance(m, nn.Linear)]
    acts = [m for m in modules if not isinstance(m, nn.Linear)]
    if not all(isinstance(a, nn.ReLU) for a in acts):
        raise ValueError("Exact decompilation needs ReLU activations; "
                         f"got {[type(a).__name__ for a in acts]}")
    obs_dim, act_dim = linears[0].in_features, linears[-1].out_features
    hidden = [l.out_features for l in linears[:-1]]
    out = MLPPolicy(obs_dim, hidden, act_dim)
    targets = [m for m in out.net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for src, dst in zip(linears, targets):
            dst.weight.copy_(src.weight.detach().cpu())
            dst.bias.copy_(src.bias.detach().cpu())
    if input_affine is not None:
        fold_input_affine(out, *input_affine)
    return out.eval()
