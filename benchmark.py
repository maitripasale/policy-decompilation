#!/usr/bin/env python3
"""
Runs every decompilation method on one environment under the same protocol
and writes results to results/<env_id>/.

    python benchmark.py --env MountainCar-v0              # training seed 0 -> results/MountainCar-v0/seed0/
    python benchmark.py --env MountainCar-v0 --seed 2     # training seed 2 -> results/MountainCar-v0/seed2/
    python benchmark.py --env CartPole-v1 --model models/trained_policy.pt --tag legacy-reinforce

Every result is scored on the test seeds (1000-1099). The main methods are
also scored once on the held-out final seeds (3000-3099), which no design
choice has used. results.json records the git commit and library versions.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import gymnasium as gym  # noqa: E402

from agents import load_policy  # noqa: E402
from decompiler import PolicyDecompiler  # noqa: E402
from envs import get_spec  # noqa: E402
from evaluate import collect_rollouts, evaluate_candidate  # noqa: E402
from compact_decompiler import CompactCertifiedDecompiler  # noqa: E402
from exact_decompiler import ExactReLUDecompiler, count_ast_nodes  # noqa: E402


def float32_box(bounds):
    """Widen bounds to the nearest float32 values outward (observations are float32)."""
    lo = np.nextafter(np.asarray(bounds[0], dtype=np.float32), np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(np.asarray(bounds[1], dtype=np.float32), np.float32(np.inf)).astype(np.float64)
    return lo, hi


FINAL_TEST_METHODS = ("tree depth 2", "tree depth 4", "tree depth 6", "tree depth 8", "weights empirical",
                      "weights certified", "weights certified 4 digits", "weights certified 3 digits",
                      "weights certified tight", "weights certified rules")


def provenance():
    """Which code produced a result: git commit, uncommitted changes, library versions."""
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    import sklearn
    import torch
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "HEAD") or "unavailable",
            "uncommitted_changes": None if status is None else bool(status),
            "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "gymnasium": gym.__version__, "scikit_learn": sklearn.__version__, "platform": platform.platform()}


def run(env_id, model_path=None, out_root="results", tag=None, curve_points=10, tree_depths=(2, 4, 6, 8),
        training_seed=0, rule_splits=255, version=None):
    spec = get_spec(env_id)
    explicit_model = bool(model_path)
    if explicit_model:
        out_dir = os.path.join(out_root, spec.env_id + (f"_{tag}" if tag else ""))
    else:
        model_path = spec.model_path(training_seed, version)
        folder = spec.env_id + (f"_{version}" if version else "") + (f"_{tag}" if tag else "")
        out_dir = os.path.join(out_root, folder, f"seed{training_seed}")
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
    final_fns = {}
    rule_decider = None

    def record(method, fn, code, extra=None):
        metrics = evaluate_candidate(spec.env_id, original, fn, spec.test_seeds,
                                     spec.env_kwargs, original_rollouts=test)
        row = {"method": method, "ast_nodes": count_ast_nodes(code), **metrics, **(extra or {})}
        rows.append(row)
        if method in FINAL_TEST_METHODS:
            final_fns[method] = fn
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

        print("[*] Weights, certified with tighter bounds + certified rules")
        compact = CompactCertifiedDecompiler(policy, spec.feature_names, spec.action_names).fit(
            X, (lo, hi), max_splits=rule_splits)
        csum = compact.summary()
        print(f"    neurons (linear bounds): {csum['neurons_linear_bounds']} | "
              f"rules {csum['certified_rules']} of {csum['regions']} regions")
        record("weights certified tight", compact.compiled_fn(rules=False), compact.exact_code(),
               {"neurons": csum["neurons_linear_bounds"], "neurons_interval": csum["neurons_interval_bounds"]})
        record("weights certified rules", compact.compiled_fn(rules=True), compact.code(),
               {"rules": {k: v for k, v in csum.items() if k != "history"},
                "decided_by_rule_pct_test": round(100.0 * float(compact.decided(test_states).mean()), 2),
                "rules_curve": csum["history"]})
        rule_decider = compact

        total = summary["switching"]
        if total:
            print("[*] Simplification curve (lossy: linearise least important neurons)")
            step = max(1, int(np.ceil(total / curve_points)))
            done = 0
            while done < total:
                n = min(step, total - done)
                cert.simplify_neurons(n)
                done += n
                record(f"weights simplified {done} removed", cert.compiled_fn(3), cert.code(3),
                       {"kept_neurons": cert.folded.num_kept, "linearised": list(cert.linearised)})

    final_test = {}
    if final_fns:
        print(f"[*] Held-out final test (seeds {spec.final_test_seeds.start}-{spec.final_test_seeds.stop - 1})")
        final_rolls = collect_rollouts(spec.env_id, original, spec.final_test_seeds, spec.env_kwargs)
        for method, fn in final_fns.items():
            m = evaluate_candidate(spec.env_id, original, fn, spec.final_test_seeds, spec.env_kwargs,
                                   original_rollouts=final_rolls)
            m.pop("episode_agreement_pct", None)
            if method == "weights certified rules" and rule_decider is not None:
                states = np.concatenate([np.array(r[0]) for r in final_rolls.values()])
                m["decided_by_rule_pct"] = round(100.0 * float(rule_decider.decided(states).mean()), 2)
            final_test[method] = m
            print(f"    {method:<34} agree {m['step_agreement_pct']:>7.3f}% "
                  f"| perfect {m['perfect_episodes']:>3}/{m['num_episodes']}", flush=True)

    result = {"env": spec.env_id, "version": version, "model": model_path, "training_seed": None if explicit_model else training_seed,
              "hidden_dims": list(policy.hidden_dims),
              "model_info": {k: v for k, v in info.get("meta", {}).items() if k in ("best_eval", "config", "legacy")},
              "bounds_note": spec.bounds_note,
              "decompile_seeds": [spec.train_seeds.start, spec.train_seeds.stop],
              "test_seeds": [spec.test_seeds.start, spec.test_seeds.stop],
              "final_test_seeds": [spec.final_test_seeds.start, spec.final_test_seeds.stop],
              "rows": rows, "final_test": final_test, "provenance": provenance(),
              "seconds": round(time.time() - t0, 1)}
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
    ap.add_argument("--seed", type=int, default=0, help="Training seed of the registered model (0, 1, 2, ...)")
    ap.add_argument("--model", default=None, help="Explicit model path (overrides --seed)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default=None, help="Suffix for the results folder")
    ap.add_argument("--curve-points", type=int, default=10)
    ap.add_argument("--rule-splits", type=int, default=255, help="Region splits for certified rules")
    ap.add_argument("--version", default=None, help="Retrained model version, e.g. v2 (models/<env>/v2/)")
    a = ap.parse_args()
    run(a.env, a.model, a.out, a.tag, a.curve_points, training_seed=a.seed, rule_splits=a.rule_splits,
        version=a.version)
