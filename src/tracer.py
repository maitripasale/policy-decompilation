import os
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from typing import Dict, Any, Optional

class ActivationTracer:
    """
    Domain-agnostic trajectory and neuron activation logger.
    Intercepts hidden representations at every step of an agent's rollout
    and provides persistent dataset export capabilities.
    """
    def __init__(self, policy: torch.nn.Module):
        self.policy = policy
        self.policy.eval()

    def collect_trajectories(
        self,
        env: gym.Env,
        num_episodes: int = 30,
        deterministic: bool = True,
        start_seed: int = 500
    ) -> Dict[str, np.ndarray]:
        all_obs = []
        all_actions = []
        all_rewards = []
        all_h1 = []
        all_h2 = []
        all_logits = []
        all_episodes = []
        all_timesteps = []

        for ep in range(num_episodes):
            obs, _ = env.reset(seed=start_seed + ep)
            done = False
            t = 0

            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, acts = self.policy.forward_with_activations(obs_t)
                    if deterministic:
                        action = torch.argmax(logits, dim=-1).item()
                    else:
                        probs = torch.softmax(logits, dim=-1)
                        action = torch.distributions.Categorical(probs).sample().item()

                all_obs.append(obs)
                all_actions.append(action)
                all_h1.append(acts["h1"].squeeze(0).cpu().numpy())
                all_h2.append(acts["h2"].squeeze(0).cpu().numpy())
                all_logits.append(logits.squeeze(0).cpu().numpy())
                all_episodes.append(ep)
                all_timesteps.append(t)

                next_obs, reward, terminated, truncated, _ = env.step(action)
                all_rewards.append(reward)
                done = terminated or truncated
                obs = next_obs
                t += 1

        data = {
            "obs": np.array(all_obs, dtype=np.float32),
            "actions": np.array(all_actions, dtype=np.int64),
            "rewards": np.array(all_rewards, dtype=np.float32),
            "h1": np.array(all_h1, dtype=np.float32),
            "h2": np.array(all_h2, dtype=np.float32),
            "logits": np.array(all_logits, dtype=np.float32),
            "episodes": np.array(all_episodes, dtype=np.int32),
            "timesteps": np.array(all_timesteps, dtype=np.int32)
        }
        return data

    @staticmethod
    def save_dataset(data: Dict[str, np.ndarray], output_dir: str = "data", prefix: str = "trajectories"):
        os.makedirs(output_dir, exist_ok=True)
        npz_path = os.path.join(output_dir, f"{prefix}.npz")
        np.savez_compressed(npz_path, **data)
        print(f"[OK] Saved full dataset to: {npz_path} ({len(data['obs'])} timesteps)")

        # Save human-readable CSV sample for inspection (first 1000 rows)
        obs_dim = data["obs"].shape[1]
        h1_dim = data["h1"].shape[1]
        h2_dim = data["h2"].shape[1]

        records = []
        sample_len = min(1000, len(data["obs"]))
        for i in range(sample_len):
            row = {
                "episode": int(data["episodes"][i]),
                "timestep": int(data["timesteps"][i]),
                "action": int(data["actions"][i]),
                "reward": float(data["rewards"][i])
            }
            for d in range(obs_dim):
                row[f"state_{d}"] = float(data["obs"][i, d])
            for d in range(h1_dim):
                row[f"L1_N{d}"] = float(data["h1"][i, d])
            for d in range(h2_dim):
                row[f"L2_N{d}"] = float(data["h2"][i, d])
            records.append(row)

        df = pd.DataFrame(records)
        csv_path = os.path.join(output_dir, f"{prefix}_sample.csv")
        df.to_csv(csv_path, index=False)
        print(f"[OK] Saved inspectable CSV sample to: {csv_path} ({sample_len} rows)")

    @staticmethod
    def load_dataset(npz_path: str = "data/trajectories.npz") -> Dict[str, np.ndarray]:
        loaded = np.load(npz_path)
        return {key: loaded[key] for key in loaded.files}

if __name__ == "__main__":
    from policy import InterpretablePolicy
    policy = InterpretablePolicy()
    policy.load_state_dict(torch.load("models/trained_policy.pt", weights_only=True))

    env = gym.make("CartPole-v1")
    tracer = ActivationTracer(policy)
    dataset = tracer.collect_trajectories(env, num_episodes=30)
    env.close()

    tracer.save_dataset(dataset, output_dir="data")
