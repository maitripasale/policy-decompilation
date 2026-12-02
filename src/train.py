import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym

from policy import InterpretablePolicy

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train_batched_pg(
    env_name: str = "CartPole-v1",
    batch_episodes: int = 8,
    max_epochs: int = 80,
    lr: float = 3e-3,
    gamma: float = 0.99,
    save_path: str = "models/trained_policy.pt"
):
    set_seed(42)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    policy = InterpretablePolicy(obs_dim=obs_dim, hidden_dims=(16, 8), act_dim=act_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    best_eval = 0.0

    print(f"[*] Training Batched Policy Gradient on {env_name}...")

    for epoch in range(1, max_epochs + 1):
        batch_obs = []
        batch_acts = []
        batch_returns = []
        ep_rewards = []

        for _ in range(batch_episodes):
            obs, _ = env.reset()
            ep_obs, ep_acts, ep_rwds = [], [], []
            done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32)
                logits = policy(obs_t)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()

                next_obs, r, term, trunc, _ = env.step(action)
                done = term or trunc

                ep_obs.append(obs)
                ep_acts.append(action)
                ep_rwds.append(r)
                obs = next_obs

            ep_rewards.append(sum(ep_rwds))

            # Discounted returns
            R = 0
            ep_rets = []
            for r in reversed(ep_rwds):
                R = r + gamma * R
                ep_rets.insert(0, R)
            batch_obs.extend(ep_obs)
            batch_acts.extend(ep_acts)
            batch_returns.extend(ep_rets)

        obs_t = torch.as_tensor(np.array(batch_obs), dtype=torch.float32)
        acts_t = torch.as_tensor(batch_acts, dtype=torch.long)
        rets_t = torch.as_tensor(batch_returns, dtype=torch.float32)

        # Normalize returns
        rets_t = (rets_t - rets_t.mean()) / (rets_t.std() + 1e-8)

        logits = policy(obs_t)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(acts_t)

        loss = -(log_probs * rets_t).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_mean = np.mean(ep_rewards)

        # Deterministic evaluation on 5 test seeds
        eval_rewards = []
        for s in range(5):
            e_obs, _ = eval_env.reset(seed=s + 200)
            e_done = False
            e_r = 0
            while not e_done:
                e_act = policy.get_action(e_obs, deterministic=True)
                e_obs, r, term, trunc, _ = eval_env.step(e_act)
                e_r += r
                e_done = term or trunc
            eval_rewards.append(e_r)
        eval_mean = float(np.mean(eval_rewards))

        if epoch % 5 == 0 or eval_mean >= 495.0:
            print(f"Epoch {epoch:2d} | Train Mean: {train_mean:5.1f} | Eval (5 seeds): {eval_mean:5.1f} (Best: {best_eval:5.1f})")

        if eval_mean >= best_eval:
            best_eval = eval_mean
            torch.save(policy.state_dict(), save_path)

        if eval_mean >= 500.0 and epoch >= 15:
            print(f"[OK] Perfect 500.0 score achieved at epoch {epoch}!")
            break

    env.close()
    eval_env.close()
    print(f"[OK] Training complete. Best checkpoint saved to {save_path} (Eval: {best_eval:.1f})")
    return policy

if __name__ == "__main__":
    train_batched_pg()
