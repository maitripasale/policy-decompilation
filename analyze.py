#!/usr/bin/env python3
"""
Analysis on top of a finished benchmark run (results/<env>/seed<k>/):

  1. Baselines: a random policy and a one-line hand-written rule, scored with
     the same protocol as every decompiled program (test and final seeds).
  2. Disagreement analysis: for every saved program, where on the original's
     test trajectories does it disagree, and is that concentrated at rare
     states, close calls or action switches? (see src/disagreement.py)

    python analyze.py --env CartPole-v1 --seed 0   -> results/CartPole-v1/seed0/analysis.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import gymnasium as gym  # noqa: E402

from agents import load_policy  # noqa: E402
from baselines import hand_rule, random_policy  # noqa: E402
from disagreement import (CATEGORIES, FLOAT_TIE_ULPS, categorise, float32_ties, output_gaps,  # noqa: E402
                          program_disagreements, switch_mask)
from envs import get_spec  # noqa: E402
from evaluate import collect_rollouts, evaluate_candidate  # noqa: E402
from exact_decompiler import compile_code, count_ast_nodes, extract_linear_layers, forward_preactivations  # noqa: E402

CLOSE_CALL_PERCENTILE = 10.0


def run(env_id, training_seed=0, run_dir=None):
    spec = get_spec(env_id)
    run_dir = run_dir or os.path.join("results", spec.env_id, f"seed{training_seed}")
    with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as f:
        bench = json.load(f)
    probe = gym.make(spec.env_id, **spec.env_kwargs)
    n_obs, n_act = probe.observation_space.shape[0], probe.action_space.n
    probe.close()
    policy, _ = load_policy(bench["model"], n_obs, n_act)
    original = lambda o: policy.get_action(o, deterministic=True)
    t0 = time.time()
    print(f"[*] {spec.env_id} | {run_dir}")

    # Reference range: what the decompilers saw.
    train = collect_rollouts(spec.env_id, original, spec.train_seeds, spec.env_kwargs)
    X = np.concatenate([np.array(r[0]) for r in train.values()]).astype(np.float64)
    ref_low, ref_high = X.min(axis=0), X.max(axis=0)

    test = collect_rollouts(spec.env_id, original, spec.test_seeds, spec.env_kwargs)
    episodes = [test[s] for s in spec.test_seeds]
    layers = extract_linear_layers(policy)
    all_states = np.concatenate([np.array(e[0], dtype=np.float64) for e in episodes])
    _, logits = forward_preactivations(layers, all_states)
    gaps = output_gaps(logits)
    threshold = float(np.percentile(gaps, CLOSE_CALL_PERCENTILE))
    with torch.no_grad():  # the deployed network computes in float32
        scores32 = policy(torch.as_tensor(all_states, dtype=torch.float32)).numpy()
    ties = float32_ties(scores32)
    labels, offset = [], 0
    for states, actions, _, _ in episodes:
        n = len(states)
        labels.append(categorise(np.array(states, dtype=np.float64), gaps[offset:offset + n],
                                 switch_mask(actions), ref_low, ref_high, threshold, ties[offset:offset + n]))
        offset += n

    # 1. Baselines
    baselines = []
    final = collect_rollouts(spec.env_id, original, spec.final_test_seeds, spec.env_kwargs)
    desc, code, fn = hand_rule(spec.env_id)
    rand_code, _ = random_policy(n_act)
    for name, label, src, make in (
            ("baseline hand rule", desc, code, lambda: fn),
            ("baseline random", "Uniform random action (fixed RNG seed 0).", rand_code,
             lambda: random_policy(n_act, seed=0)[1])):
        m = evaluate_candidate(spec.env_id, original, make(), spec.test_seeds, spec.env_kwargs,
                               original_rollouts=test)
        prog = make()
        profile = program_disagreements(prog, episodes, labels)
        mf = evaluate_candidate(spec.env_id, original, make(), spec.final_test_seeds, spec.env_kwargs,
                                original_rollouts=final)
        mf.pop("episode_agreement_pct", None)
        baselines.append({"method": name, "description": label, "code": src,
                          "ast_nodes": count_ast_nodes(src), **m, "final_test": mf,
                          "disagreements": profile})
        print(f"    {name:<22} agree {m['step_agreement_pct']:>7.3f}% | perfect {m['perfect_episodes']:>3} "
              f"| return {m['candidate_mean_return']:.1f} (orig {m['original_mean_return']:.1f})", flush=True)

    # 2. Disagreement profile of every saved program
    by_file = {r["method"].replace(" ", "_").replace("/", "-"): r["method"] for r in bench["rows"]}
    programs = {}
    for fname in sorted(os.listdir(os.path.join(run_dir, "programs"))):
        stem = fname[:-3]
        if stem not in by_file:
            continue
        with open(os.path.join(run_dir, "programs", fname), encoding="utf-8") as f:
            prog = compile_code(f.read())
        profile = program_disagreements(prog, episodes, labels)
        programs[by_file[stem]] = profile
        if profile["disagreements"]:
            cats = profile["categories"]
            print(f"    {by_file[stem]:<34} {profile['disagreements']:>5} disagreements | "
                  + " ".join(f"{c} {cats[c]['share_of_disagreements_pct']:5.1f}% (x{cats[c]['enrichment']})"
                             for c in cats), flush=True)

    base_rates = {c: round(100.0 * float(np.mean(np.concatenate(labels) == c)), 2)
                  for c in CATEGORIES}
    out = {"env": spec.env_id, "training_seed": bench.get("training_seed"), "model": bench["model"],
           "definitions": {"close_call": f"output gap <= {CLOSE_CALL_PERCENTILE:.0f}th percentile of test steps "
                                         f"({threshold:.6g})",
                           "rare_state": "a feature outside the min-max range of the decompilation states",
                           "switch_moment": "original action changes within 2 steps",
                           "float_tie": f"the network's two best float32 outputs are within {FLOAT_TIE_ULPS} "
                                        "float32 spacings (equal up to rounding)",
                           "priority": " > ".join(CATEGORIES)},
           "reference_range": {"low": ref_low.tolist(), "high": ref_high.tolist()},
           "base_rates_pct": base_rates, "baselines": baselines, "programs": programs,
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(run_dir, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] base rates {base_rates} -> {run_dir}/analysis.json ({out['seconds']}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="Explicit results folder (e.g. a tagged run)")
    a = ap.parse_args()
    run(a.env, a.seed, a.run_dir)
