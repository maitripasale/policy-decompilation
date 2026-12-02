#!/usr/bin/env python3
"""
Runs every decompilation method on one environment under the same protocol
and writes results to results/<env_id>/.

    python benchmark.py --env CartPole-v1 --model models/trained_policy.pt
"""
import argparse
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from policy import InterpretablePolicy
from tracer import ActivationTracer
from decompiler import PolicyDecompiler
from exact_decompiler import ExactReLUDecompiler, count_ast_nodes
from evaluate import collect_rollouts, evaluate_candidate
from envs import get_spec


def load_policy(path, env):
    policy = InterpretablePolicy(obs_dim=env.observation_space.shape[0], hidden_dims=(16, 8),
                                 act_dim=env.action_space.n)
    policy.load_state_dict(torch.load(path, weights_only=True))
    policy.eval()
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--model", default="models/trained_policy.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--curve-steps", type=int, default=2,
                    help="Linearise this many extra neurons between curve points")
    args = ap.parse_args()

    spec = get_spec(args.env)
    out_dir = os.path.join(args.out, spec.env_id)
    os.makedirs(os.path.join(out_dir, "programs"), exist_ok=True)

    env = gym.make(spec.env_id, **spec.env_kwargs)
    policy = load_policy(args.model, env)
    traces = ActivationTracer(policy).collect_trajectories(
        env, num_episodes=len(spec.train_seeds), start_seed=spec.train_seeds.start)
    env.close()
    X, A = traces["obs"], traces["actions"]
    original = lambda o: policy.get_action(o, deterministic=True)

    t0 = time.time()
    print(f"[*] Recording original policy on {len(spec.test_seeds)} test seeds...")
    rollouts = collect_rollouts(spec.env_id, original, spec.test_seeds, spec.env_kwargs)
    test_states = np.concatenate([np.array(r[0]) for r in rollouts.values()])

    rows = []

    def record(method, fn, code, extra=None):
        metrics = evaluate_candidate(spec.env_id, original, fn, spec.test_seeds,
                                     spec.env_kwargs, original_rollouts=rollouts)
        row = {"method": method, "ast_nodes": count_ast_nodes(code), **metrics, **(extra or {})}
        rows.append(row)
        fname = method.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
        with open(os.path.join(out_dir, "programs", f"{fname}.py"), "w", encoding="utf-8") as f:
            f.write(code)
        print(f"    {method:<38} AST {row['ast_nodes']:>5} | agree {row['step_agreement_pct']:>7.3f}% "
              f"| perfect {row['perfect_episodes']:>3}/{row['num_episodes']} "
              f"| return {row['candidate_mean_return']:>6.1f}")

    # 1. Behavioural baseline: decision tree fitted to (state, action) pairs.
    print("[*] Behavioural decision tree (baseline)")
    for depth in (2, 4, 6, 8):
        tree = PolicyDecompiler(feature_names=spec.feature_names)
        tree.fit(X, A, max_depth=depth, ccp_alpha=0.001)
        record(f"tree depth {depth}", tree.compiled_fn, tree.python_code)

    # 2. Weight-based, empirical folding.
    print("[*] Weight-based decompiler, empirical folding (training states)")
    emp = ExactReLUDecompiler(policy, spec.feature_names).fit(X)
    record("weights empirical", emp.compiled_fn(), emp.code(), {"neurons": emp.summary()})

    # 3. Weight-based, certified folding + simplification curve.
    if spec.certified_bounds:
        lo, hi = map(np.array, spec.certified_bounds)
        outside = int(np.any((test_states < lo) | (test_states > hi), axis=1).sum())
        print(f"[*] Weight-based decompiler, certified box ({outside} of {len(test_states)} "
              f"test states fall outside the box)")
        cert = ExactReLUDecompiler(policy, spec.feature_names).fit(X, spec.certified_bounds)
        summary = cert.summary()
        record("weights certified", cert.compiled_fn(), cert.code(),
               {"neurons": summary, "test_states_outside_box": outside})
        for digits in (4, 3, 2):
            record(f"weights certified {digits} digits", cert.compiled_fn(digits), cert.code(digits))

        print("[*] Simplification curve (lossy: linearise least important neurons)")
        total = summary["switching"]
        done = 0
        while done < total:
            step = min(args.curve_steps, total - done)
            cert.simplify_neurons(step)
            done += step
            record(f"weights simplified -{done} neurons", cert.compiled_fn(3), cert.code(3),
                   {"kept_neurons": cert.folded.num_kept, "linearised": list(cert.linearised)})

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"env": spec.env_id, "model": args.model, "bounds_note": spec.bounds_note,
                   "train_seeds": [spec.train_seeds.start, spec.train_seeds.stop],
                   "test_seeds": [spec.test_seeds.start, spec.test_seeds.stop],
                   "rows": rows}, f, indent=2)
    plot_curve(rows, os.path.join(out_dir, "size_vs_agreement.png"), spec.env_id)
    print(f"[OK] {len(rows)} results written to {out_dir} in {time.time() - t0:.0f}s")


def plot_curve(rows, path, env_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = {"Decision tree (behavioural)": lambda m: m.startswith("tree"),
              "Weights (mechanistic)": lambda m: m.startswith("weights")}
    for label, pick in groups.items():
        pts = sorted((r["ast_nodes"], r["step_agreement_pct"]) for r in rows if pick(r["method"]))
        if pts:
            ax.plot(*zip(*pts), marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Program size (AST nodes, log scale)")
    ax.set_ylabel("Step agreement with original on test seeds (%)")
    ax.set_title(f"Program size vs. faithfulness - {env_id}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
