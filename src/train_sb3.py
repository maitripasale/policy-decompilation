"""
Reproducible policy training with Stable-Baselines3 (DQN or PPO).

    python src/train_sb3.py configs/MountainCar-v0.json        # the config's seed
    python src/train_sb3.py configs/MountainCar-v0.json 1      # training seed 1 -> *_s1.pt

The config fixes the algorithm, hyperparameters, network size and seed. The
policy is exported to an `MLPPolicy` (ReLU only) every `eval_freq` steps,
evaluated deterministically on fixed evaluation seeds (disjoint from the
decompilation and test seeds), and the best export is saved together with the
full config and its evaluation scores.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from agents import export_sb3, save_policy, unit_box_affine  # noqa: E402


class AffineObservation(gym.ObservationWrapper):
    """Fixed (non-learned) observation rescaling: x' = scale * x + shift."""

    def __init__(self, env, scale, shift):
        super().__init__(env)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.shift = np.asarray(shift, dtype=np.float32)
        low = env.observation_space.low * self.scale + self.shift
        high = env.observation_space.high * self.scale + self.shift
        self.observation_space = gym.spaces.Box(np.minimum(low, high), np.maximum(low, high),
                                                dtype=np.float32)

    def observation(self, obs):
        return (obs * self.scale + self.shift).astype(np.float32)


def evaluate_policy_fixed_seeds(policy, env_id, seeds, env_kwargs=None):
    env = gym.make(env_id, **(env_kwargs or {}))
    returns = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            done, total = False, 0.0
            while not done:
                obs, r, term, trunc, _ = env.step(policy.get_action(obs))
                total += r
                done = term or trunc
            returns.append(total)
    finally:
        env.close()
    return float(np.mean(returns)), float(np.min(returns))


def with_training_seed(config: dict, seed: int) -> dict:
    """Same config, different training seed. Seed k (k != the config's own seed)
    saves next to the registered model as *_s<k>.pt, so seed 0 keeps its path."""
    config = dict(config)
    if int(seed) != int(config["seed"]):
        root, ext = config["output"].rsplit(".", 1)
        config["output"] = f"{root}_s{int(seed)}.{ext}"
    config["seed"] = int(seed)
    return config


def train(config: dict) -> dict:
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    env_id, algo, seed = config["env_id"], config["algo"].lower(), int(config["seed"])
    out_path = config["output"]
    eval_seeds = range(*config.get("eval_seeds", [2000, 2020]))
    hp = dict(config["hyperparams"])
    policy_kwargs = {"net_arch": list(config["hidden_dims"]), "activation_fn": nn.ReLU}

    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = int(config.get("n_envs", 1))
    affine, wrapper, wrapper_kwargs = None, None, None
    if config.get("scale_obs_to_unit_box"):
        # Rescale with the environment's fixed observation bounds (not running
        # statistics); folded exactly into the first layer at export time.
        probe = gym.make(env_id, **(config.get("env_kwargs") or {}))
        affine = unit_box_affine(probe.observation_space.low, probe.observation_space.high)
        probe.close()
        wrapper, wrapper_kwargs = AffineObservation, {"scale": affine[0], "shift": affine[1]}
    venv = make_vec_env(env_id, n_envs=n_envs, seed=seed, env_kwargs=config.get("env_kwargs"),
                        wrapper_class=wrapper, wrapper_kwargs=wrapper_kwargs)

    if algo == "dqn":
        model = DQN("MlpPolicy", venv, seed=seed, policy_kwargs=policy_kwargs, verbose=0, **hp)
    elif algo == "ppo":
        policy_kwargs["net_arch"] = {"pi": list(config["hidden_dims"]),
                                     "vf": list(config.get("value_hidden_dims", config["hidden_dims"]))}
        model = PPO("MlpPolicy", venv, seed=seed, policy_kwargs=policy_kwargs, verbose=0, **hp)
    else:
        raise ValueError(f"Unknown algo {algo!r}")

    best = {"mean": -np.inf}
    history = []

    class EvalExport(BaseCallback):
        def __init__(self, every):
            super().__init__()
            self.every, self.next_at = every, every

        def _on_step(self):
            if self.num_timesteps >= self.next_at:
                self.next_at += self.every
                pol = export_sb3(self.model, input_affine=affine)
                mean, worst = evaluate_policy_fixed_seeds(pol, env_id, eval_seeds, config.get("env_kwargs"))
                history.append({"timesteps": int(self.num_timesteps), "eval_mean": mean, "eval_min": worst})
                print(f"  step {self.num_timesteps:>8} | eval mean {mean:8.2f} | min {worst:8.2f}", flush=True)
                if mean > best["mean"]:
                    best.update(mean=mean, min=worst, timesteps=int(self.num_timesteps))
                    meta = {"config": config, "best_eval": dict(best), "history": history,
                            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                         "gymnasium": gym.__version__,
                                         "stable_baselines3": __import__("stable_baselines3").__version__}}
                    save_policy(pol, out_path, env_id, meta)
                if "stop_at_eval_mean" in config and mean >= config["stop_at_eval_mean"]:
                    return False
            return True

    t0 = time.time()
    print(f"[*] Training {algo.upper()} on {env_id} | net {config['hidden_dims']} | seed {seed}", flush=True)
    model.learn(total_timesteps=int(config["total_timesteps"]),
                callback=EvalExport(int(config.get("eval_freq", 5000))))
    venv.close()
    best["train_seconds"] = round(time.time() - t0, 1)
    print(f"[OK] Best eval mean {best['mean']:.2f} at {best.get('timesteps')} steps -> {out_path} "
          f"({best['train_seconds']}s)")
    threshold = config.get("success_threshold")
    if threshold is not None and best["mean"] < threshold:
        print(f"[WARN] Best eval {best['mean']:.2f} is below the success threshold {threshold}.")
    return best


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python src/train_sb3.py configs/<env>.json [training_seed]")
    with open(sys.argv[1], encoding="utf-8") as f:
        cfg = json.load(f)
    train(with_training_seed(cfg, int(sys.argv[2])) if len(sys.argv) == 3 else cfg)
