import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

class NeuronCorrelationAnalyzer:
    """
    Analyzes neuron co-activation, trajectory dynamics, and functional specialization.
    Reveals how neurons correlate across trajectories and drive decisions.
    """
    def __init__(self, trace_data: Dict[str, np.ndarray]):
        self.trace_data = trace_data
        self.obs = trace_data["obs"]
        self.actions = trace_data["actions"]
        self.h1 = trace_data["h1"]  # (T, 16)
        self.h2 = trace_data["h2"]  # (T, 8)
        self.H = np.concatenate([self.h1, self.h2], axis=1)  # (T, 24)
        self.neuron_names = [f"L1_N{i}" for i in range(self.h1.shape[1])] + \
                            [f"L2_N{i}" for i in range(self.h2.shape[1])]

    def compute_correlation_matrix(self) -> np.ndarray:
        # Standardize features across time
        stds = np.std(self.H, axis=0)
        # Avoid division by zero for inactive neurons
        active_mask = stds > 1e-6
        corr_matrix = np.zeros((self.H.shape[1], self.H.shape[1]))
        if np.any(active_mask):
            corr = np.corrcoef(self.H[:, active_mask], rowvar=False)
            idx = np.where(active_mask)[0]
            for i, actual_i in enumerate(idx):
                for j, actual_j in enumerate(idx):
                    corr_matrix[actual_i, actual_j] = corr[i, j]
        return corr_matrix

    def compute_action_correlations(self) -> Dict[str, float]:
        corrs = {}
        for i, name in enumerate(self.neuron_names):
            std = np.std(self.H[:, i])
            if std > 1e-6:
                c = np.corrcoef(self.H[:, i], self.actions)[0, 1]
                corrs[name] = float(c) if not np.isnan(c) else 0.0
            else:
                corrs[name] = 0.0
        return corrs

    def generate_report_plot(self, save_path: str = "artifacts/neuron_correlations.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        corr_matrix = self.compute_correlation_matrix()
        action_corrs = self.compute_action_correlations()

        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])

        # Plot 1: Full Neuron Co-Activation Heatmap
        ax1 = fig.add_subplot(gs[0, :])
        sns.heatmap(
            corr_matrix,
            xticklabels=self.neuron_names,
            yticklabels=self.neuron_names,
            cmap="vlag",
            center=0,
            vmin=-1,
            vmax=1,
            cbar_kws={"label": "Pearson Correlation (r)"},
            ax=ax1
        )
        ax1.set_title("Neuron Co-Activation Correlation Matrix", fontsize=13, fontweight="bold")
        ax1.axvline(16, color="black", linestyle="--", linewidth=1.5, label="Layer Boundary")
        ax1.axhline(16, color="black", linestyle="--", linewidth=1.5)

        # Plot 2: Neuron-to-Action Correlation
        ax2 = fig.add_subplot(gs[1, 0])
        sorted_action_corrs = sorted(action_corrs.items(), key=lambda x: x[1])
        names, vals = zip(*sorted_action_corrs)
        colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in vals]
        ax2.barh(names, vals, color=colors)
        ax2.set_xlabel("Correlation with Action = 1 (Push Right)")
        ax2.set_title("Functional Specialization: Action Driver Neurons", fontsize=11, fontweight="bold")
        ax2.axvline(0, color="gray", linestyle="--", alpha=0.7)

        # Plot 3: Trajectory Trace (First 100 timesteps)
        ax3 = fig.add_subplot(gs[1, 1])
        steps = min(120, len(self.H))
        t = np.arange(steps)

        # Pick the top positive driver and top negative driver
        top_pos = sorted_action_corrs[-1][0]
        top_neg = sorted_action_corrs[0][0]
        idx_pos = self.neuron_names.index(top_pos)
        idx_neg = self.neuron_names.index(top_neg)

        # Normalize activations for visualization
        h_pos = self.H[:steps, idx_pos]
        h_neg = self.H[:steps, idx_neg]
        pole_angle = self.obs[:steps, 2]

        ax3.plot(t, pole_angle, label="Pole Angle (State[2])", color="black", linewidth=2.0)
        ax3.plot(t, h_pos / (np.max(h_pos) + 1e-6), label=f"Driver (+): {top_pos}", color="#2ecc71", linestyle="-.")
        ax3.plot(t, h_neg / (np.max(h_neg) + 1e-6), label=f"Driver (-): {top_neg}", color="#e74c3c", linestyle=":")
        ax3.set_xlabel("Trajectory Timestep (t)")
        ax3.set_ylabel("Normalized Activation / Angle")
        ax3.set_title("Trajectory Dynamics: Neurons Firing in Lockstep with Physics", fontsize=11, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=9)
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"[OK] Saved neuron correlation visual to: {save_path}")

        # Return key findings
        return {
            "top_positive_driver": top_pos,
            "top_positive_corr": sorted_action_corrs[-1][1],
            "top_negative_driver": top_neg,
            "top_negative_corr": sorted_action_corrs[0][1],
        }

if __name__ == "__main__":
    import gymnasium as gym
    import torch
    from policy import InterpretablePolicy
    from tracer import ActivationTracer

    policy = InterpretablePolicy()
    policy.load_state_dict(torch.load("models/trained_policy.pt", weights_only=True))

    env = gym.make("CartPole-v1")
    tracer = ActivationTracer(policy)
    traces = tracer.collect_trajectories(env, num_episodes=25)
    env.close()

    analyzer = NeuronCorrelationAnalyzer(traces)
    findings = analyzer.generate_report_plot("artifacts/neuron_correlations.png")
    print("Correlation Findings:", findings)
