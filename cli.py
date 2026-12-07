#!/usr/bin/env python3
import argparse
import json
import logging
import os
import sys
import numpy as np
import torch
import gymnasium as gym

# Ensure src/ is on python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from policy import InterpretablePolicy
from tracer import ActivationTracer
from correlations import NeuronCorrelationAnalyzer
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler
from verify import RoundTripVerifier

def setup_logger(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )

# -----------------------------------------------------------------------------
# COMMAND: TRAIN
# -----------------------------------------------------------------------------
def cmd_train(args):
    logging.info(f"Starting policy training on environment: {args.env}")
    from train import train_batched_pg
    policy = train_batched_pg(
        env_name=args.env,
        batch_episodes=args.batch_episodes,
        max_epochs=args.max_epochs,
        lr=args.lr,
        save_path=args.output
    )
    logging.info(f"Training completed successfully. Checkpoint saved to: {args.output}")

# -----------------------------------------------------------------------------
# COMMAND: TRACE
# -----------------------------------------------------------------------------
def cmd_trace(args):
    logging.info(f"Tracing neuron activations for model: {args.model} on {args.env}")
    env = gym.make(args.env)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    policy = InterpretablePolicy(obs_dim=obs_dim, hidden_dims=(16, 8), act_dim=act_dim)
    policy.load_state_dict(torch.load(args.model, weights_only=True))
    policy.eval()

    tracer = ActivationTracer(policy)
    data = tracer.collect_trajectories(env, num_episodes=args.episodes, start_seed=args.start_seed)
    env.close()

    tracer.save_dataset(data, output_dir=args.output_dir, prefix=args.prefix)
    logging.info(f"Traced {len(data['obs'])} steps across {args.episodes} episodes.")

# -----------------------------------------------------------------------------
# COMMAND: CORRELATE
# -----------------------------------------------------------------------------
def cmd_correlate(args):
    logging.info(f"Computing neuron correlation matrix from: {args.dataset}")
    data = ActivationTracer.load_dataset(args.dataset)
    analyzer = NeuronCorrelationAnalyzer(data)
    findings = analyzer.generate_report_plot(save_path=args.plot_output)
    logging.info(f"Neuron correlation findings: {findings}")

# -----------------------------------------------------------------------------
# COMMAND: DECOMPILE
# -----------------------------------------------------------------------------
def cmd_decompile(args):
    logging.info(f"Decompiling policy from dataset: {args.dataset}")
    data = ActivationTracer.load_dataset(args.dataset)
    obs_dim = data["obs"].shape[1]

    feature_names = args.feature_names.split(",") if args.feature_names else None
    decompiler = PolicyDecompiler(feature_names=feature_names)
    stats = decompiler.fit(data["obs"], data["actions"], max_depth=args.max_depth, ccp_alpha=args.ccp_alpha)

    decompiler.save_code(args.code_output)
    logging.info(f"Decompilation complete:")
    logging.info(f"  - Action Agreement (on dataset): {stats['train_action_agreement']*100:.2f}%")
    logging.info(f"  - AST Node Count: {stats['ast_node_count']}")
    logging.info(f"  - Max Depth: {stats['max_depth']}")
    logging.info(f"  - Number of Leaves: {stats['n_leaves']}")

# -----------------------------------------------------------------------------
# COMMAND: RECOMPILE
# -----------------------------------------------------------------------------
def cmd_recompile(args):
    logging.info(f"Recompiling decision tree into Handwired neural network...")
    data = ActivationTracer.load_dataset(args.dataset)
    obs_dim = data["obs"].shape[1]
    num_actions = int(np.max(data["actions"]) + 1)

    decompiler = PolicyDecompiler()
    decompiler.fit(data["obs"], data["actions"], max_depth=args.max_depth)

    recompiler = PolicyRecompiler(decompiler)
    net = recompiler.recompile(obs_dim=obs_dim, num_actions=num_actions)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(net.state_dict(), args.output)
    logging.info(f"Handwired network synthesized and saved to: {args.output}")

# -----------------------------------------------------------------------------
# COMMAND: VERIFY
# -----------------------------------------------------------------------------
def cmd_verify(args):
    logging.info(f"Executing 100-seed round-trip verification check...")
    from verify import run_verification
    report = run_verification(model_path=args.model, save_report_path=args.output)
    logging.info(f"Verification summary:")
    logging.info(f"  - Action Agreement: {report['action_agreement_pct']}%")
    logging.info(f"  - Original Score: {report['orig_mean_return']}")
    logging.info(f"  - Recompiled Score: {report['recompiled_mean_return']}")

# -----------------------------------------------------------------------------
# COMMAND: WEB
# -----------------------------------------------------------------------------
def cmd_web(args):
    logging.info(f"Starting interactive web dashboard on http://{args.host}:{args.port}")
    web_server_path = os.path.join(os.path.dirname(__file__), "web", "server.py")
    os.system(f"{sys.executable} -u \"{web_server_path}\" --port {args.port} --host {args.host}")

# -----------------------------------------------------------------------------
# COMMAND: DEMO
# -----------------------------------------------------------------------------
def cmd_demo(args):
    from demo import run_demo
    run_demo()

# -----------------------------------------------------------------------------
# RESEARCH PIPELINE COMMANDS
# -----------------------------------------------------------------------------
def cmd_train_rl(args):
    from train_sb3 import train, with_training_seed
    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    train(config if args.seed is None else with_training_seed(config, args.seed))


def cmd_benchmark(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from benchmark import run
    run(args.env, args.model, "results", args.tag, args.curve_points, training_seed=args.seed)


def cmd_decompile_weights(args):
    from agents import load_policy
    from envs import get_spec
    from evaluate import collect_rollouts
    from exact_decompiler import ExactReLUDecompiler
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from benchmark import float32_box

    spec = get_spec(args.env)
    env = gym.make(spec.env_id, **spec.env_kwargs)
    policy, _ = load_policy(args.model or spec.default_model, env.observation_space.shape[0], env.action_space.n)
    env.close()
    rolls = collect_rollouts(spec.env_id, policy.get_action, spec.train_seeds, spec.env_kwargs)
    X = np.concatenate([np.array(r[0]) for r in rolls.values()]).astype(np.float64)
    bounds = float32_box(spec.certified_bounds) if spec.certified_bounds else None
    dec = ExactReLUDecompiler(policy, spec.feature_names).fit(X, bounds)
    logging.info(f"Neurons: {dec.summary()}")
    code = dec.code(args.digits)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(code)
        logging.info(f"Wrote {args.output}")
    else:
        print(code)


def cmd_planted(args):
    import runpy
    sys.argv = [sys.argv[0]]  # run every planted rule
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_planted.py"),
                   run_name="__main__")


def cmd_app(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from app.server.main import main as app_main
    app_main(["--port", str(args.port)])


def cmd_report(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_report import main as report_main
    report_main()


# -----------------------------------------------------------------------------
# MAIN CLI DISPATCHER
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Policy Decompiler: Reverse-Engineering & Recompiling RL Policies into Readable Code",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Subcommand: train
    p_train = subparsers.add_parser("train", help="Train a minimal interpretable policy")
    p_train.add_argument("--env", type=str, default="CartPole-v1", help="Gymnasium environment ID")
    p_train.add_argument("--max-epochs", type=int, default=60, help="Max training epochs")
    p_train.add_argument("--batch-episodes", type=int, default=8, help="Episodes per policy gradient batch")
    p_train.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    p_train.add_argument("--output", type=str, default="models/trained_policy.pt", help="Path to save model")

    # Subcommand: trace
    p_trace = subparsers.add_parser("trace", help="Collect rollouts and record neuron activations")
    p_trace.add_argument("--env", type=str, default="CartPole-v1", help="Gymnasium environment ID")
    p_trace.add_argument("--model", type=str, default="models/trained_policy.pt", help="Policy weights path")
    p_trace.add_argument("--episodes", type=int, default=30, help="Number of episodes to trace")
    p_trace.add_argument("--start-seed", type=int, default=500, help="Starting random seed")
    p_trace.add_argument("--output-dir", type=str, default="data", help="Output directory for dataset")
    p_trace.add_argument("--prefix", type=str, default="trajectories", help="Filename prefix")

    # Subcommand: correlate
    p_corr = subparsers.add_parser("correlate", help="Compute neuron correlation matrix and driver neurons")
    p_corr.add_argument("--dataset", type=str, default="data/trajectories.npz", help="Trajectory dataset path")
    p_corr.add_argument("--plot-output", type=str, default="artifacts/neuron_correlations.png", help="Plot save path")

    # Subcommand: decompile
    p_dec = subparsers.add_parser("decompile", help="Decompile activations into Python AST if/else code")
    p_dec.add_argument("--dataset", type=str, default="data/trajectories.npz", help="Trajectory dataset path")
    p_dec.add_argument("--max-depth", type=int, default=4, help="Maximum decision tree depth")
    p_dec.add_argument("--ccp-alpha", type=float, default=0.001, help="Cost-complexity pruning alpha")
    p_dec.add_argument("--feature-names", type=str, default="cart_x,cart_v,pole_theta,pole_omega", help="Comma-separated feature names")
    p_dec.add_argument("--code-output", type=str, default="artifacts/decompiled_policy.py", help="Output Python file")

    # Subcommand: recompile
    p_rec = subparsers.add_parser("recompile", help="Recompile decision rules into Handwired PyTorch network")
    p_rec.add_argument("--dataset", type=str, default="data/trajectories.npz", help="Trajectory dataset path")
    p_rec.add_argument("--max-depth", type=int, default=4, help="Maximum decision tree depth")
    p_rec.add_argument("--output", type=str, default="models/recompiled_policy.pt", help="Path to save recompiled model")

    # Subcommand: verify
    p_ver = subparsers.add_parser("verify", help="Execute 100-seed round-trip action agreement check")
    p_ver.add_argument("--model", type=str, default="models/trained_policy.pt", help="Original policy weights path")
    p_ver.add_argument("--output", type=str, default="artifacts/verification_report.json", help="Path to save report")

    # Subcommand: demo
    p_demo = subparsers.add_parser("demo", help="Run the full 5-phase demo with 3-panel dashboard")

    # Subcommand: web
    p_web = subparsers.add_parser("web", help="Launch interactive graphical web app on localhost")
    p_web.add_argument("--port", type=int, default=5000, help="Port to serve on")
    p_web.add_argument("--host", type=str, default="127.0.0.1", help="Host interface")

    # --- Research pipeline (multi-environment) ---------------------------------
    p_tsb = subparsers.add_parser("train-rl", help="Train a ReLU policy with SB3 from a JSON config")
    p_tsb.add_argument("config", help="e.g. configs/MountainCar-v0.json")
    p_tsb.add_argument("--seed", type=int, default=None,
                       help="Training seed (default: the config's). Seed k != 0 saves to *_s<k>.pt")

    p_bench = subparsers.add_parser("benchmark", help="Run every decompiler on one environment")
    p_bench.add_argument("--env", default="CartPole-v1")
    p_bench.add_argument("--seed", type=int, default=0,
                         help="Training seed of the registered model to benchmark (0, 1, 2, ...)")
    p_bench.add_argument("--model", default=None, help="Explicit model path (overrides --seed)")
    p_bench.add_argument("--tag", default=None)
    p_bench.add_argument("--curve-points", type=int, default=10)

    p_dw = subparsers.add_parser("decompile-weights",
                                 help="Write the weight-based program for one model (certified if bounds are known)")
    p_dw.add_argument("--env", default="CartPole-v1")
    p_dw.add_argument("--model", default=None)
    p_dw.add_argument("--digits", type=int, default=None, help="Round coefficients (lossy)")
    p_dw.add_argument("--output", default=None, help="Output .py path (default: print)")

    subparsers.add_parser("planted", help="Run planted-program validation")
    subparsers.add_parser("report", help="Write results/SUMMARY.md from all results")
    p_app = subparsers.add_parser("app", help="Launch the Policy Decompilation Explorer on http://127.0.0.1:8000")
    p_app.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    setup_logger(args.verbose)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "train": cmd_train,
        "trace": cmd_trace,
        "correlate": cmd_correlate,
        "decompile": cmd_decompile,
        "recompile": cmd_recompile,
        "verify": cmd_verify,
        "demo": cmd_demo,
        "web": cmd_web,
        "train-rl": cmd_train_rl,
        "benchmark": cmd_benchmark,
        "decompile-weights": cmd_decompile_weights,
        "planted": cmd_planted,
        "report": cmd_report,
        "app": cmd_app,
    }

    dispatch[args.command](args)

if __name__ == "__main__":
    main()
