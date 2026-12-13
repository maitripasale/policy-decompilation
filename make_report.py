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
                      "weights certified", "weights certified tight", "weights certified rules",
                      "weights certified 4 digits", "weights certified 3 digits")
DISAGREEMENT_METHODS = ("tree depth 4", "tree depth 8", "weights empirical", "weights certified",
                        "weights certified 4 digits",
                        "weights certified 3 digits", "baseline hand rule")
KEY_METHODS = ("tree depth 4", "tree depth 8", "weights empirical", "weights certified",
               "weights certified tight", "weights certified rules", "weights certified 3 digits")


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
    for name in ("baseline hand rule", "baseline random"):
        cells, agrees, f_match, f_steps, f_perfect, f_eps = [], [], 0.0, 0, 0, 0
        for r in results:
            b = next((x for x in r.get("_analysis", {}).get("baselines", []) if x["method"] == name), None)
            if b is None:
                cells.append("-")
                continue
            agrees.append(b["step_agreement_pct"])
            cells.append(f"{b['step_agreement_pct']:.2f}% / {b['perfect_episodes']}")
            ft = b["final_test"]
            f_match += ft["step_agreement_pct"] * ft["steps_evaluated"] / 100.0
            f_steps += ft["steps_evaluated"]
            f_perfect += ft["perfect_episodes"]
            f_eps += ft["num_episodes"]
        if agrees:
            final = f"{100.0 * f_match / f_steps:.2f}% / {f_perfect} of {f_eps}" if f_steps else "-"
            lines.append(f"| *{name}* | " + " | ".join(cells) + f" | {sum(agrees) / len(agrees):.2f}% | {final} |")
    hand = next((b for r in results for b in r.get("_analysis", {}).get("baselines", [])
                 if b["method"] == "baseline hand rule"), None)
    if hand:
        lines += ["", f"Hand rule ({hand['ast_nodes']} AST nodes, written before any result was seen): "
                      f"{hand['description']} Its own return on the test seeds: {hand['candidate_mean_return']:.1f}."]
    lines.append("")
    lines += compact_section(results)
    lines += disagreement_section(results)
    return lines


def compact_section(results):
    """Tighter bounds and certified rules: size and coverage, per agent."""
    rows = []
    for r in results:
        get = lambda m: next((x for x in r["rows"] if x["method"] == m), None)  # noqa: E731
        cert, tight, rules = get("weights certified"), get("weights certified tight"), get("weights certified rules")
        if not (cert and tight and rules):
            continue
        sw_i = tight["neurons_interval"]["switching"]
        sw_l = tight["neurons"]["switching"]
        info = rules["rules"]
        final = r.get("final_test", {}).get("weights certified rules", {}).get("decided_by_rule_pct")
        rows.append(f"| {r['training_seed']} | {sw_i} -> {sw_l} | {cert['ast_nodes']} -> {tight['ast_nodes']} "
                    f"({100.0 * (tight['ast_nodes'] - cert['ast_nodes']) / cert['ast_nodes']:+.0f}%) | "
                    f"{info['certified_rules']} | {rules['ast_nodes']} | {rules['decided_by_rule_pct_test']:.1f}% | "
                    f"{'-' if final is None else f'{final:.1f}%'} | "
                    f"{tight['step_agreement_pct']:.2f}% / {rules['step_agreement_pct']:.2f}% |")
    if not rows:
        return []
    return ["**Tighter bounds and certified rules** (both proven exact on the whole box). "
            "Switching neurons and exact-formula size with interval bounds -> with linear (CROWN-style) bounds; "
            "certified rules: regions where the network is proven to always pick one action, answered in one line, "
            "with the exact formula as fallback. Decided = share of visited states answered by a rule.", "",
            "| Seed | Switching neurons | Exact formula, AST nodes | Rules | Rules program, AST nodes "
            "| Decided (test) | Decided (final test) | Agreement, tight / rules |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"] + rows + [""]


def disagreement_section(results):
    """Where programs disagree with the original, pooled over training seeds."""
    with_analysis = [r for r in results if "_analysis" in r]
    if not with_analysis:
        return []
    cats = ("float_tie", "rare_state", "close_call", "switch_moment", "other")
    lines = ["**Where programs disagree with the original** (test seeds, all agents pooled). "
             "Each cell: share of the program's disagreements in that situation, and in brackets how many "
             "times more often than that situation occurs overall. The first row is the base rate.", "",
             "| Program | Disagreements | Float32 tie | Rare state | Close call | Switch moment | Other |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    total_steps, base = 0, {c: 0.0 for c in cats}
    for r in with_analysis:
        a = r["_analysis"]
        steps = next(iter(a["programs"].values()))["steps"] if a["programs"] else 0
        total_steps += steps
        for c in cats:
            base[c] += a["base_rates_pct"].get(c, 0.0) * steps / 100.0
    lines.append("| *all test steps* | - | " + " | ".join(
        f"{100.0 * base[c] / total_steps:.1f}%" for c in cats) + " |")
    for method in DISAGREEMENT_METHODS:
        n_dis, counts = 0, {c: 0 for c in cats}
        for r in with_analysis:
            a = r["_analysis"]
            p = a["programs"].get(method) or next(
                (b["disagreements"] for b in a["baselines"] if b["method"] == method), None)
            if p is None:
                break
            n_dis += p["disagreements"]
            for c in cats:
                counts[c] += p["categories"].get(c, {}).get("disagreements", 0)
        else:
            if not n_dis:
                lines.append(f"| {method} | 0 | - | - | - | - | - |")
                continue
            cells = []
            for c in cats:
                share = counts[c] / n_dis
                rate = base[c] / total_steps
                cells.append(f"{100.0 * share:.1f}% (x{share / rate:.1f})" if rate > 0 else f"{100.0 * share:.1f}%")
            lines.append(f"| {method} | {n_dis} | " + " | ".join(cells) + " |")
    d = with_analysis[0]["_analysis"]["definitions"]
    lines += ["", f"Float32 tie: {d.get('float_tie', 'n/a')}. Close call: the original's best and second-best outputs are within its 10% smallest gaps. "
                  f"Rare state: {d['rare_state']}. Switch moment: {d['switch_moment']}. "
                  f"Each step gets the first category that applies ({d['priority']}).", ""]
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
        analysis = os.path.join(os.path.dirname(path), "analysis.json")
        if os.path.exists(analysis):
            with open(analysis, encoding="utf-8") as f:
                res["_analysis"] = json.load(f)
        # Group by results folder (results/<env>[_<version>]/seed<k>/), so a
        # retrained version of an environment gets its own section.
        by_env.setdefault(os.path.basename(os.path.dirname(os.path.dirname(path))), []).append(res)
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
