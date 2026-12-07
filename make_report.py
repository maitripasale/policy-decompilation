#!/usr/bin/env python3
"""
Collects results/<env>/seed<k>/results.json (one per trained agent), tagged
runs in results/<env>_<tag>/ and results/planted/results.json into
results/SUMMARY.md: a cross-seed table per environment, per-agent detail with
95% intervals and provenance, and the planted-program checks.

    python make_report.py
"""
import glob
import json
import os

CROSS_SEED_METHODS = ("tree depth 2", "tree depth 4", "tree depth 6", "tree depth 8", "weights empirical",
                      "weights certified", "weights certified 4 digits", "weights certified 3 digits")
KEY_METHODS = ("tree depth 4", "tree depth 8", "weights empirical", "weights certified",
               "weights certified 3 digits")


def _ci(r, key):
    ci = r.get(key)
    return f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""


def _shown_rows(rows):
    shown = [r for r in rows if r["method"] in KEY_METHODS]
    simp = [r for r in rows if r["method"].startswith("weights simplified")]
    if simp:  # the smallest simplified program, and the most faithful one under 300 nodes
        shown.append(min(simp, key=lambda r: r["ast_nodes"]))
        under = [r for r in simp if r["ast_nodes"] <= 300]
        if under:
            shown.append(max(under, key=lambda r: r["step_agreement_pct"]))
    seen, out = set(), []
    for r in shown:
        if r["method"] not in seen:
            seen.add(r["method"])
            out.append(r)
    return out


def env_section(res, heading="###"):
    rows = res["rows"]
    seed = res.get("training_seed")
    who = f"training seed {seed}" if seed is not None else "explicit model"
    lines = [f"{heading} {res['env']}, {who}  (policy {res['hidden_dims']}, `{res['model']}`)", ""]
    best = res.get("model_info", {}).get("best_eval")
    if best:
        lines.append(f"Original policy: mean return {best['mean']:.1f} on evaluation seeds.  ")
    lines.append(f"Certified box: {res['bounds_note']}  ")
    lines.append(f"Decompiled on seeds {res['decompile_seeds'][0]}-{res['decompile_seeds'][1] - 1}, "
                 f"tested on unseen seeds {res['test_seeds'][0]}-{res['test_seeds'][1] - 1}.  ")
    prov = res.get("provenance")
    if prov:
        dirty = " (with uncommitted changes)" if prov.get("uncommitted_changes") else ""
        lines.append(f"Code: commit `{prov['git_commit'][:7]}`{dirty}; torch {prov['torch']}, "
                     f"gymnasium {prov['gymnasium']}, scikit-learn {prov['scikit_learn']}.")
    lines.append("")
    if any("step_agreement_ci95" in r for r in rows):
        lines.append("Brackets are 95% intervals: step agreement resamples whole episodes; "
                     "perfect episodes use the Wilson interval.")
        lines.append("")
    lines.append("| Method | AST nodes | Step agreement | Perfect episodes | Closed-loop agreement | Return (original) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in _shown_rows(rows):
        lines.append(f"| {r['method']} | {r['ast_nodes']} | {r['step_agreement_pct']:.3f}%{_ci(r, 'step_agreement_ci95')} | "
                     f"{r['perfect_episodes']}/{r['num_episodes']}{_ci(r, 'perfect_episodes_ci95')} | "
                     f"{r.get('closed_loop_agreement_pct', float('nan')):.3f}% | "
                     f"{r.get('candidate_mean_return', float('nan')):.1f} ({r['original_mean_return']:.1f}) |")
    cert = next((r for r in rows if r["method"] == "weights certified"), None)
    if cert and "neurons" in cert:
        n = cert["neurons"]
        lines.append("")
        lines.append(f"Neurons (certified): {n['dead']} dead, {n['always_on']} always on, "
                     f"{n['switching']} switching of {n['total_hidden_neurons']}; "
                     f"{n['linear_regions_visited']} linear regions visited on decompilation states; "
                     f"{cert.get('test_states_outside_box', 0)} test states outside the box.")
    lines.append("")
    return lines


def cross_seed_section(env, results):
    """One table per environment: every key method across all training seeds."""
    results = sorted(results, key=lambda r: r["training_seed"])
    seeds = [r["training_seed"] for r in results]
    lines = [f"## {env}: {len(seeds)} independently trained agent(s), seeds {', '.join(map(str, seeds))}", ""]
    rets = [r.get("model_info", {}).get("best_eval", {}).get("mean") for r in results]
    lines.append("Original agents' mean return on evaluation seeds: "
                 + ", ".join(f"seed {s}: {v:.1f}" if v is not None else f"seed {s}: n/a"
                             for s, v in zip(seeds, rets)) + ".")
    lines.append("")
    lines.append("Each seed cell: step agreement / perfect episodes out of 100, on test seeds 1000-1099. "
                 "The last column pools the held-out final test (seeds 3000-3099) over all agents.")
    lines.append("")
    lines += ["| Method | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean agreement | Final test, pooled |",
              "|---|" + "---:|" * (len(seeds) + 2)]
    for method in CROSS_SEED_METHODS:
        cells, agrees, f_match, f_steps, f_perfect, f_eps = [], [], 0.0, 0, 0, 0
        for r in results:
            row = next((x for x in r["rows"] if x["method"] == method), None)
            if row is None:
                cells.append("-")
                continue
            agrees.append(row["step_agreement_pct"])
            cells.append(f"{row['step_agreement_pct']:.2f}% / {row['perfect_episodes']}")
            ft = r.get("final_test", {}).get(method)
            if ft:
                f_match += ft["step_agreement_pct"] * ft["steps_evaluated"] / 100.0
                f_steps += ft["steps_evaluated"]
                f_perfect += ft["perfect_episodes"]
                f_eps += ft["num_episodes"]
        if not agrees:
            continue
        final = f"{100.0 * f_match / f_steps:.2f}% / {f_perfect} of {f_eps}" if f_steps else "-"
        lines.append(f"| {method} | " + " | ".join(cells) + f" | {sum(agrees) / len(agrees):.2f}% | {final} |")
    lines.append("")
    return lines


def planted_section(results):
    lines = ["## Planted-program validation", "",
             "A network is trained to imitate a known rule, then decompiled without access to the rule.", "",
             "| Rule | Network = rule | Certified program = network | Features recovered | Boundary cosine | One-rule program = planted rule |",
             "|---|---:|---:|---|---:|---:|"]
    for r in results:
        rec = r["recovery"]
        cos = rec.get("cosine_to_planted_direction")
        lines.append(f"| `{r['source']}` | {100 * r['imitator_agree_rule_rollouts']:.2f}% | "
                     f"{100 * r['certified_equals_network_box']:.4f}% | "
                     f"{', '.join(rec['final_features_used'])} ({'match' if rec['features_match'] else 'expected ' + ', '.join(rec['expected_features'])}) | "
                     f"{'-' if cos is None else f'{cos:.4f}'} | {100 * rec['final_agree_rule_rollouts']:.2f}% |")
    lines.append("")
    lines.append("Network = rule and one-rule agreement are on the network's own rollouts; "
                 "certified = network is on 20,000 uniform samples from the whole box.")
    lines.append("")
    return lines


def main():
    lines = ["# Benchmark results", "",
             "Generated by `make_report.py` from `results/<env>/seed<k>/results.json` "
             "(and tagged runs in `results/<env>_<tag>/`).", ""]
    by_env, tagged = {}, []
    for path in sorted(glob.glob(os.path.join("results", "*", "seed*", "results.json"))):
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        by_env.setdefault(res["env"], []).append(res)
    for path in sorted(glob.glob(os.path.join("results", "*", "results.json"))):
        if os.path.basename(os.path.dirname(path)) == "planted":
            continue
        with open(path, encoding="utf-8") as f:
            tagged.append((os.path.basename(os.path.dirname(path)), json.load(f)))
    for env in sorted(by_env):
        lines += cross_seed_section(env, by_env[env])
    lines += ["## Per-agent detail", ""]
    for env in sorted(by_env):
        for res in sorted(by_env[env], key=lambda r: r["training_seed"]):
            lines += env_section(res)
    if tagged:
        lines += ["## Other runs", ""]
        for name, res in tagged:
            lines += [f"Folder `results/{name}/`.", ""] + env_section(res)
    planted = os.path.join("results", "planted", "results.json")
    if os.path.exists(planted):
        with open(planted, encoding="utf-8") as f:
            lines += planted_section(json.load(f))
    with open(os.path.join("results", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
