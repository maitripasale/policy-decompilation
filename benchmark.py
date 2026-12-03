#!/usr/bin/env python3
"""
Runs every decompilation method on one environment under the same protocol
and writes results to results/<env_id>/.

    python benchmark.py --env MountainCar-v0
    python benchmark.py --env CartPole-v1 --model models/trained_policy.pt --tag legacy
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import gymnasium as gym  # noqa: E402

from agents import load_policy  # noqa: E402
from decompiler import PolicyDecompiler  # noqa: E402
from envs import get_spec  # noqa: E402
from evaluate import collect_rollouts, evaluate_candidate  # noqa: E402
from exact_decompiler import ExactReLUDecompiler, count_ast_nodes  # noqa: E402


def float32_box(bounds):
    """Widen bounds to the nearest float32 values outward (observations are float32)."""
    lo = np.nextafter(np.asarray(bounds[0], dtype=np.float32), np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(np.asarray(bounds[1], dtype=np.float32), np.float32(np.inf)).astype(np.float64)
    return lo, hi


def run(env_id, model_path=None, out_root="results", tag=None, curve_points=10, tree_depths=(2, 4, 6, 8)):
    spec = get_spec(env_id)
    model_path = model_path or spec.default_model
    out_dir = os.path.join(out_root, spec.env_id + (f"_{tag}" if tag else ""))
    os.makedirs(os.path.join(out_dir, "programs"), exist_ok=True)

    probe = gym.make(spec.env_id, **spec.env_kwargs)
    policy, info = load_policy(model_path, probe.observation_space.shape[0], probe.action_space.n)
    probe.close()
    original = lambda o: policy.get_action(o, deterministic=True)

    t0 = time.time()
    print(f"[*] {spec.env_id} | model {model_path} | hidden {list(policy.hidden_dims)}")
    train = collect_rollouts(spec.env_id, original, spec.train_seeds, spec.env_kwargs)
    X = np.concatenate([np.array(r[0]) for r in train.values()]).astype(np.float64)
    A = np.concatenate([np.array(r[1]) for r in train.values()])
    test = collect_rollouts(spec.env_id, original, spec.test_seeds, spec.env_kwargs)
    test_states = np.concatenate([np.array(r[0]) for r in test.values()])
    print(f"    decompile on {len(X)} states ({len(spec.train_seeds)} episodes), "
          f"test on {len(test_states)} states ({len(spec.test_seeds)} episodes)")

    rows = []

    def record(method, fn, code, extra=None):
        metrics = evaluate_candidate(spec.env_id, original, fn, spec.test_seeds,
                                     spec.env_kwargs, original_rollouts=test)
        row = {"method": method, "ast_nodes": count_ast_nodes(code), **metrics, **(extra or {})}
        rows.append(row)
        fname = method.replace(" ", "_").replace("/", "-")
        with open(os.path.join(out_dir, "programs", f"{fname}.py"), "w", encoding="utf-8") as f:
            f.write(code)
        print(f"    {method:<34} AST {row['ast_nodes']:>6} | agree {row['step_agreement_pct']:>7.3f}% "
              f"| perfect {row['perfect_episodes']:>3}/{row['num_episodes']} "
              f"| return {row['candidate_mean_return']:>7.1f} (orig {row['original_mean_return']:.1f})",
              flush=True)

    print("[*] Behavioural decision tree (baseline)")
    for depth in tree_depths:
        tree = PolicyDecompiler(feature_names=spec.feature_names)
        tree.fit(X, A, max_depth=depth)
        record(f"tree depth {depth}", tree.compiled_fn, tree.python_code)

    print("[*] Weights, empirical folding")
    emp = ExactReLUDecompiler(policy, spec.feature_names).fit(X)
    record("weights empirical", emp.compiled_fn(), emp.code(), {"neurons": emp.summary()})

    if spec.certified_bounds:
        lo, hi = float32_box(spec.certified_bounds)
        outside = int(np.any((test_states < lo) | (test_states > hi), axis=1).sum())
        print(f"[*] Weights, certified box ({outside} of {len(test_states)} test states outside the box)")
        cert = ExactReLUDecompiler(policy, spec.feature_names).fit(X, (lo, hi))
        summary = cert.summary()
        print(f"    neurons: {summary['dead']} dead, {summary['always_on']} always on, "
              f"{summary['switching']} switching (of {summary['total_hidden_neurons']})")
        record("weights certified", cert.compiled_fn(), cert.code(),
               {"neurons": summary, "test_states_outside_box": outside})
        for digits in (4, 3):
            record(f"weights certified {digits} digits", cert.compiled_fn(digits), cert.code(digits))

        total = summary["switching"]
        if total:
            print("[*] Simplification curve (lossy: linearise least important neurons)")
            step = max(1, int(np.ceil(total / curve_points)))
            done = 0
            while done < total:
                n = min(step, total - done)
                cert.simplify_neurons(n)
                done += n
                record(f"weights simplified -{done} neurons", cert.compiled_fn(3), cert.code(3),
                       {"kept_neurons": cert.folded.num_kept, "linearised": list(cert.linearised)})

    result = {"env": spec.env_id, "model": model_path, "hidden_dims": list(policy.hidden_dims),
              "model_info": {k: v for k, v in info.get("meta", {}).items() if k in ("best_eval", "config", "legacy")},
              "bounds_note": spec.bounds_note,
              "decompile_seeds": [spec.train_seeds.start, spec.train_seeds.stop],
              "test_seeds": [spec.test_seeds.start, spec.test_seeds.stop],
              "rows": rows, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_curve(rows, os.path.join(out_dir, "size_vs_agreement.png"), spec.env_id)
    print(f"[OK] {len(rows)} results -> {out_dir} ({result['seconds']}s)")
    return result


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--model", default=None, help="Defaults to the environment's registered model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default=None, help="Suffix for the results folder")
    ap.add_argument("--curve-points", type=int, default=10)
    a = ap.parse_args()
    run(a.env, a.model, a.out, a.tag, a.curve_points)
