import os
import sys
import json
import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt

# Ensure src/ is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from policy import InterpretablePolicy
from tracer import ActivationTracer
from correlations import NeuronCorrelationAnalyzer
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler
from verify import RoundTripVerifier

def run_demo():
    print("=" * 80)
    print(" PROJECT 209: DECOMPILE A POLICY (ROUND-TRIP RECOMPILATION & INTERPRETABILITY)")
    print(" Testbed Domain #1: CartPole-v1 | Architecture: Domain-Agnostic PolicyDecompiler")
    print("=" * 80)

    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # -------------------------------------------------------------------------
    # STAGE 1: LOAD THE TRAINED POLICY
    # -------------------------------------------------------------------------
    print("\n[PHASE 1] Loading Trained Black-Box Policy...")
    model_path = "models/trained_policy.pt"
    if not os.path.exists(model_path):
        print(f"[-] Checkpoint {model_path} not found. Running quick training...")
        from train import train_batched_pg
        train_batched_pg(save_path=model_path)

    orig_policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
    orig_policy.load_state_dict(torch.load(model_path, weights_only=True))
    orig_policy.eval()
    print(f"[OK] Policy loaded: 2-layer MLP (16 + 8 = 24 hidden neurons, 226 parameters)")

    # -------------------------------------------------------------------------
    # STAGE 2: NEURON CORRELATION & ACTIVATION TRACING
    # -------------------------------------------------------------------------
    print("\n[PHASE 2] Tracing Hidden Neuron Activations across Trajectories...")
    env = gym.make("CartPole-v1")
    tracer = ActivationTracer(orig_policy)
    traces = tracer.collect_trajectories(env, num_episodes=30)
    env.close()

    total_steps = len(traces["obs"])
    print(f"[OK] Traced {total_steps} timesteps across 30 full episode trajectories.")

    print("[*] Computing Neuron Co-Activation Correlation Matrix...")
    analyzer = NeuronCorrelationAnalyzer(traces)
    corr_findings = analyzer.generate_report_plot("artifacts/neuron_correlations.png")
    print(f"[OK] Top positive action driver neuron: {corr_findings['top_positive_driver']} (r = {corr_findings['top_positive_corr']:.3f})")
    print(f"[OK] Top negative action driver neuron: {corr_findings['top_negative_driver']} (r = {corr_findings['top_negative_corr']:.3f})")
    print(f"[OK] Generated co-activation heatmap at: artifacts/neuron_correlations.png")

    # -------------------------------------------------------------------------
    # STAGE 3: DECOMPILATION & FIDELITY-VS-LENGTH (AST) CURVE
    # -------------------------------------------------------------------------
    print("\n[PHASE 3] Decompiling Weights & Activations into Python AST Code...")
    feature_names = ["cart_x", "cart_v", "pole_theta", "pole_omega"]
    decompiler = PolicyDecompiler(feature_names=feature_names)

    # Depth sweep to generate the Pareto Curve (Fidelity vs AST Code Length)
    depths = [2, 3, 4, 5, 6, 8]
    pareto_data = []

    print("    Computing Fidelity vs. Code Length (AST) trade-off:")
    for d in depths:
        stats = decompiler.fit(traces["obs"], traces["actions"], max_depth=d, ccp_alpha=0.001)
        pareto_data.append({
            "depth": d,
            "ast_nodes": stats["ast_node_count"],
            "agreement": round(stats["train_action_agreement"] * 100.0, 2),
            "n_leaves": stats["n_leaves"]
        })
        print(f"    - Depth {d:2d} | AST Nodes: {stats['ast_node_count']:3d} | Action Agreement: {stats['train_action_agreement']*100:.2f}% | Leaves: {stats['n_leaves']:2d}")

    # Plot Pareto Curve
    ast_vals = [p["ast_nodes"] for p in pareto_data]
    acc_vals = [p["agreement"] for p in pareto_data]

    plt.figure(figsize=(8, 5))
    plt.plot(ast_vals, acc_vals, marker="o", color="#2980b9", linewidth=2.5, markersize=8)
    for p in pareto_data:
        plt.annotate(f"Depth {p['depth']}\n({p['ast_nodes']} nodes, {p['agreement']}%)",
                     (p['ast_nodes'], p['agreement']),
                     textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    plt.title("Fidelity vs. Code Length (AST) Pareto Curve (CartPole-v1)", fontsize=12, fontweight="bold")
    plt.xlabel("Program Complexity (AST Node Count - Lower is Better)")
    plt.ylabel("Action Agreement (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("artifacts/fidelity_vs_ast_curve.png", dpi=200)
    plt.close()
    print("[OK] Saved Fidelity-vs-AST curve to: artifacts/fidelity_vs_ast_curve.png")

    # Final decompiler chosen at balanced depth 4
    final_stats = decompiler.fit(traces["obs"], traces["actions"], max_depth=4, ccp_alpha=0.001)
    decompiler.save_code("artifacts/decompiled_policy.py")

    # -------------------------------------------------------------------------
    # STAGE 4: HANDWIRED RECOMPILATION & 100-SEED VERIFICATION
    # -------------------------------------------------------------------------
    print("\n[PHASE 4] Recompiling Code back into Handwired Neural Network...")
    recompiler = PolicyRecompiler(decompiler)
    recompiled_net = recompiler.recompile(obs_dim=4, num_actions=2)
    torch.save(recompiled_net.state_dict(), "models/recompiled_policy.pt")
    print("[OK] Synthesized Handwired network with exact mathematical weights: models/recompiled_policy.pt")

    print("\n[PHASE 5] Executing Round-Trip Verification Oracle across 100 Unseen Seeds...")
    verifier = RoundTripVerifier(orig_policy, recompiled_net, decompiler.compiled_fn)
    report = verifier.verify_100_seeds(env_name="CartPole-v1", num_seeds=100, start_seed=1000)
    report["ast_node_count"] = final_stats["ast_node_count"]
    report["max_depth"] = final_stats["max_depth"]

    with open("artifacts/verification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # -------------------------------------------------------------------------
    # 3-PANEL DEMO DASHBOARD SUMMARY (The Challenge Deliverable)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("                     3-PANEL VERIFICATION DASHBOARD")
    print("=" * 80)
    print(f"| {'PANEL 1: ORIGINAL POLICY':<24} | {'PANEL 2: DECOMPILED CODE':<24} | {'PANEL 3: RECOMPILED NET':<24} |")
    print("-" * 80)
    print(f"| {'Model: 2-layer MLP':<24} | {'Language: Python 3':<24} | {'Model: Handwired ReLU':<24} |")
    print(f"| {'Parameters: 226 weights':<24} | {'AST Nodes: ' + str(final_stats['ast_node_count']):<24} | {'Weights: Mathematically Fixed':<24} |")
    print(f"| {'Mean Score: ' + str(report['orig_mean_return']) + '/500':<24} | {'Max Depth: ' + str(final_stats['max_depth']):<24} | {'Mean Score: ' + str(report['recompiled_mean_return']) + '/500':<24} |")
    print("=" * 80)
    print(f"\n[KEY FINDINGS]")
    print(f"1. 100-Seed Action Agreement: {report['action_agreement_pct']}% across {report['total_timesteps_evaluated']} timesteps.")
    print(f"2. Score Parity: Original = {report['orig_mean_return']} vs Recompiled = {report['recompiled_mean_return']} (Delta: +{report['return_difference']}).")
    print(f"3. Neuron Drivers: Neuron {corr_findings['top_positive_driver']} directly drives right-push actions (r = {corr_findings['top_positive_corr']:.3f}).")
    print(f"4. Artifacts Generated:")
    print(f"   - Heatmap: artifacts/neuron_correlations.png")
    print(f"   - Pareto Curve: artifacts/fidelity_vs_ast_curve.png")
    print(f"   - Extracted Code: artifacts/decompiled_policy.py")
    print(f"   - Verification Log: artifacts/verification_report.json")
    print("=" * 80)

if __name__ == "__main__":
    run_demo()
