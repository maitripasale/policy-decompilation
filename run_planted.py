#!/usr/bin/env python3
"""
Planted-program validation (see src/planted.py).

    python run_planted.py            # all rules -> results/planted/
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agents import save_policy  # noqa: E402
from benchmark import float32_box  # noqa: E402
from exact_decompiler import ExactReLUDecompiler, count_ast_nodes  # noqa: E402
from planted import (RULES, boundary_direction, cosine, rollout_states,  # noqa: E402
                     train_imitator)


def batch_actions(module, X, binary):
    with torch.no_grad():
        out = module(torch.as_tensor(X, dtype=torch.float64)).numpy()
    return (out[:, 0] > 0).astype(int) if binary else out.argmax(1)


def net_actions(net, X):
    with torch.no_grad():
        return net(torch.as_tensor(X, dtype=torch.float32)).argmax(1).numpy()


def used_features(folded, feature_names, rel_tol=0.05):
    """Features whose coefficient anywhere in the program is >= rel_tol of the largest."""
    mags = {f: 0.0 for f in feature_names}
    for coef, _ in folded.exprs.values():
        for f in feature_names:
            mags[f] = max(mags[f], abs(coef.get(f, 0.0)))
    top = max(mags.values()) or 1.0
    return sorted(f for f, m in mags.items() if m >= rel_tol * top)


def run_rule(rule, out_dir):
    t0 = time.time()
    print(f"\n[*] {rule.name}: {rule.source}")
    net, train_info = train_imitator(rule)
    save_policy(net, os.path.join(out_dir, f"{rule.name}.pt"), rule.env_id,
                {"planted_rule": rule.source, **train_info})

    lo, hi = float32_box(rule.bounds)
    rng = np.random.default_rng(123)
    X_box = rng.uniform(lo, hi, size=(20000, len(lo)))
    X_roll = rollout_states(rule.env_id, lambda o: net.get_action(o), range(1000, 1030)).astype(np.float64)
    X_roll = X_roll[np.all((X_roll >= lo) & (X_roll <= hi), axis=1)]
    rule_box = np.array([rule.fn(x) for x in X_box])
    rule_roll = np.array([rule.fn(x) for x in X_roll])
    net_box, net_roll = net_actions(net, X_box), net_actions(net, X_roll)
    print(f"    imitator: train acc {train_info['train_accuracy']:.4f} | agrees with rule "
          f"{np.mean(net_box == rule_box):.4f} (box), {np.mean(net_roll == rule_roll):.4f} (own rollouts)")

    ref = np.concatenate([X_roll, X_box[:5000]])
    dec = ExactReLUDecompiler(net, rule.feature_names).fit(ref, (lo, hi))
    s = dec.summary()
    binary = dec.folded.binary_score
    cert_box = batch_actions(dec.recompile(), X_box, binary)
    print(f"    certified: {s['switching']} switching of {s['total_hidden_neurons']} neurons | "
          f"program == network on {np.mean(cert_box == net_box):.6f} of box samples")

    steps = []
    while True:
        folded = dec.folded
        mod = dec.recompile()
        a_box, a_roll = batch_actions(mod, X_box, binary), batch_actions(mod, X_roll, binary)
        step = {
            "kept_neurons": folded.num_kept,
            "ast_nodes": count_ast_nodes(dec.code(3)),
            "agree_network_box": float(np.mean(a_box == net_box)),
            "agree_network_rollouts": float(np.mean(a_roll == net_roll)),
            "agree_rule_box": float(np.mean(a_box == rule_box)),
            "agree_rule_rollouts": float(np.mean(a_roll == rule_roll)),
            "features_used": used_features(folded, rule.feature_names),
        }
        steps.append(step)
        if folded.num_kept == 0:
            break
        dec.simplify_neurons(1)

    final = steps[-1]
    direction = boundary_direction(dec.folded.exprs, rule)
    recovered = {
        "final_program": dec.code(3),
        "final_features_used": final["features_used"],
        "expected_features": rule.features_used,
        "features_match": sorted(rule.features_used) == final["features_used"],
        "final_agree_rule_rollouts": final["agree_rule_rollouts"],
        "final_agree_rule_box": final["agree_rule_box"],
    }
    if rule.linear_direction and direction:
        recovered["boundary_direction"] = {k: round(v, 4) for k, v in direction.items()}
        recovered["cosine_to_planted_direction"] = round(cosine(direction, rule.linear_direction), 5)
    good = [st for st in steps if st["agree_rule_rollouts"] >= 0.99]
    recovered["smallest_program_99pct_rule_rollouts"] = min(good, key=lambda st: st["ast_nodes"]) if good else None

    print(f"    one-rule program uses {final['features_used']} (expected {rule.features_used}); "
          f"agrees with planted rule {final['agree_rule_rollouts']:.4f} (rollouts), "
          f"{final['agree_rule_box']:.4f} (box)"
          + (f"; boundary cosine {recovered['cosine_to_planted_direction']}" if "cosine_to_planted_direction" in recovered else ""))
    print("    " + dec.code(3).replace("\n", "\n    ").rstrip())
    return {"rule": rule.name, "env": rule.env_id, "source": rule.source, "imitator": train_info,
            "imitator_agree_rule_box": float(np.mean(net_box == rule_box)),
            "imitator_agree_rule_rollouts": float(np.mean(net_roll == rule_roll)),
            "certified_summary": s,
            "certified_equals_network_box": float(np.mean(cert_box == net_box)),
            "simplification": steps, "recovery": recovered, "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    out_dir = os.path.join("results", "planted")
    os.makedirs(out_dir, exist_ok=True)
    names = sys.argv[1:]
    results = [run_rule(r, out_dir) for r in RULES if not names or r.name in names]
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] {len(results)} planted rules -> {out_dir}/results.json")
