import json
import os
import gymnasium as gym
import numpy as np
import torch
from typing import Dict, Any, Tuple

from policy import InterpretablePolicy
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler

class RoundTripVerifier:
    """
    Round-trip verification oracle.
    Tests action agreement between the original policy, the decompiled Python code,
    and the recompiled Handwired neural network across 100 unseen evaluation seeds.
    """
    def __init__(self, original_policy: torch.nn.Module, recompiled_net: torch.nn.Module, decompiled_fn):
        self.original_policy = original_policy
        self.recompiled_net = recompiled_net
        self.decompiled_fn = decompiled_fn

    def verify_100_seeds(
        self,
        env_name: str = "CartPole-v1",
        num_seeds: int = 100,
        start_seed: int = 1000
    ) -> Dict[str, Any]:
        env = gym.make(env_name)

        total_timesteps = 0
        exact_matches = 0
        code_matches = 0
        code_vs_net_matches = 0
        code_perfect_seeds = 0
        seed_agreements = []
        orig_returns = []
        rec_returns = []

        for i in range(num_seeds):
            seed = start_seed + i
            obs, _ = env.reset(seed=seed)
            done = False

            ep_steps = 0
            ep_matches = 0
            ep_code_matches = 0
            ep_code_vs_net = 0
            ep_orig_r = 0

            # Run original policy to generate ground truth trajectory
            orig_states = []
            orig_actions = []

            while not done:
                act_orig = self.original_policy.get_action(obs, deterministic=True)
                orig_states.append(obs)
                orig_actions.append(act_orig)

                next_obs, r, term, trunc, _ = env.step(act_orig)
                done = term or trunc
                ep_orig_r += r
                obs = next_obs

            # Now test recompiled network on the exact same trajectory states
            for s, a_orig in zip(orig_states, orig_actions):
                a_rec = self.recompiled_net.get_action(s, deterministic=True)
                a_code = self.decompiled_fn(s)

                if a_orig == a_rec:
                    ep_matches += 1
                if a_orig == a_code:
                    ep_code_matches += 1
                if a_code == a_rec:
                    ep_code_vs_net += 1
                ep_steps += 1

            total_timesteps += ep_steps
            exact_matches += ep_matches
            code_matches += ep_code_matches
            code_vs_net_matches += ep_code_vs_net
            if ep_code_matches == ep_steps:
                code_perfect_seeds += 1
            seed_acc = (ep_matches / ep_steps) * 100.0 if ep_steps > 0 else 100.0
            seed_agreements.append(seed_acc)
            orig_returns.append(ep_orig_r)

            # Evaluate recompiled net playing autonomously on the same seed
            obs_rec, _ = env.reset(seed=seed)
            done_rec = False
            ep_rec_r = 0
            while not done_rec:
                a_rec = self.recompiled_net.get_action(obs_rec, deterministic=True)
                obs_rec, r, term, trunc, _ = env.step(a_rec)
                done_rec = term or trunc
                ep_rec_r += r
            rec_returns.append(ep_rec_r)

        env.close()

        overall_agreement = (exact_matches / total_timesteps) * 100.0

        report = {
            "num_seeds": num_seeds,
            "total_timesteps_evaluated": total_timesteps,
            "exact_action_matches": exact_matches,
            "action_agreement_pct": round(overall_agreement, 3),
            "mean_seed_agreement_pct": round(float(np.mean(seed_agreements)), 3),
            "perfect_agreement_seeds": int(sum(1 for acc in seed_agreements if acc == 100.0)),
            "code_action_agreement_pct": round(100.0 * code_matches / total_timesteps, 3),
            "code_perfect_seeds": code_perfect_seeds,
            "code_vs_recompiled_agreement_pct": round(100.0 * code_vs_net_matches / total_timesteps, 3),
            "orig_mean_return": round(float(np.mean(orig_returns)), 2),
            "recompiled_mean_return": round(float(np.mean(rec_returns)), 2),
            "return_difference": round(float(np.mean(rec_returns) - np.mean(orig_returns)), 2)
        }
        return report

def run_verification(
    model_path: str = "models/trained_policy.pt",
    save_report_path: str = "artifacts/verification_report.json"
):
    # 1. Load trained policy
    orig_policy = InterpretablePolicy()
    orig_policy.load_state_dict(torch.load(model_path, weights_only=True))

    # 2. Decompile policy using rollouts
    env = gym.make("CartPole-v1")
    from tracer import ActivationTracer
    tracer = ActivationTracer(orig_policy)
    traces = tracer.collect_trajectories(env, num_episodes=30)
    env.close()

    decompiler = PolicyDecompiler(feature_names=["x", "v", "theta", "omega"])
    decompile_stats = decompiler.fit(traces["obs"], traces["actions"], max_depth=4)

    # 3. Recompile into Handwired Network
    recompiler = PolicyRecompiler(decompiler)
    recompiled_net = recompiler.recompile(obs_dim=4, num_actions=2)

    # 4. Verify across 100 unseen seeds
    verifier = RoundTripVerifier(orig_policy, recompiled_net, decompiler.compiled_fn)
    report = verifier.verify_100_seeds(env_name="CartPole-v1", num_seeds=100, start_seed=1000)
    report["ast_node_count"] = decompile_stats["ast_node_count"]
    report["max_depth"] = decompile_stats["max_depth"]

    os.makedirs(os.path.dirname(save_report_path), exist_ok=True)
    with open(save_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[OK] Verification complete. Report saved to: {save_report_path}")
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    run_verification()
