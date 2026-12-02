import os
import sys
import json
import numpy as np
import torch
import gymnasium as gym
from flask import Flask, jsonify, request, send_from_directory, send_file

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from policy import InterpretablePolicy
from decompiler import PolicyDecompiler
from recompiler import PolicyRecompiler

app = Flask(__name__, static_folder=".")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "trained_policy.pt")
REPORT_PATH = os.path.join(ROOT_DIR, "artifacts", "verification_report.json")
CODE_PATH = os.path.join(ROOT_DIR, "artifacts", "decompiled_policy.py")
CSV_PATH = os.path.join(ROOT_DIR, "data", "trajectories_sample.csv")

# Global cached models
_orig_policy = None
_recompiled_net = None
_decompiler = None

def get_models():
    global _orig_policy, _recompiled_net, _decompiler
    if _orig_policy is None and os.path.exists(MODEL_PATH):
        _orig_policy = InterpretablePolicy(obs_dim=4, hidden_dims=(16, 8), act_dim=2)
        _orig_policy.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        _orig_policy.eval()

        # Load dataset to fit decompiler
        npz_path = os.path.join(ROOT_DIR, "data", "trajectories.npz")
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            _decompiler = PolicyDecompiler(feature_names=["cart_x", "cart_v", "pole_theta", "pole_omega"])
            _decompiler.fit(data["obs"], data["actions"], max_depth=4)

            recompiler = PolicyRecompiler(_decompiler)
            _recompiled_net = recompiler.recompile(obs_dim=4, num_actions=2)

    return _orig_policy, _recompiled_net, _decompiler

@app.route("/")
def index():
    return send_file(os.path.join(os.path.dirname(__file__), "index.html"))

@app.route("/artifacts/<path:filename>")
def serve_artifacts(filename):
    return send_from_directory(os.path.join(ROOT_DIR, "artifacts"), filename)

@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory(os.path.join(ROOT_DIR, "data"), filename)

@app.route("/api/status")
def api_status():
    report = {}
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r") as f:
            report = json.load(f)

    code = ""
    if os.path.exists(CODE_PATH):
        with open(CODE_PATH, "r") as f:
            code = f.read()

    return jsonify({
        "status": "ready",
        "report": report,
        "decompiled_code": code
    })

@app.route("/api/rollout")
def api_rollout():
    seed = int(request.args.get("seed", 1000))
    max_steps = int(request.args.get("max_steps", 500))

    orig_pol, rec_net, dec = get_models()
    if orig_pol is None:
        return jsonify({"error": "Models not loaded. Train first."}), 500

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    done = False

    frames = []
    t = 0
    total_reward = 0
    agreements = 0

    while not done and t < max_steps:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, acts = orig_pol.forward_with_activations(obs_t)
            a_orig = torch.argmax(logits, dim=-1).item()

        a_rec = rec_net.get_action(obs, deterministic=True) if rec_net else a_orig
        a_code = dec.predict(obs) if dec else a_orig

        is_agree = (a_orig == a_rec)
        if is_agree:
            agreements += 1

        # Determine which rule fired
        x, v, theta, omega = obs
        rule_desc = f"omega = {omega:.3f}, theta = {theta:.3f}"

        frames.append({
            "t": t,
            "cart_x": float(obs[0]),
            "cart_v": float(obs[1]),
            "pole_theta": float(obs[2]),
            "pole_omega": float(obs[3]),
            "action_orig": int(a_orig),
            "action_rec": int(a_rec),
            "action_code": int(a_code),
            "agree": bool(is_agree),
            "rule": rule_desc,
            "h1": [float(val) for val in acts["h1"].squeeze(0).numpy()],
            "h2": [float(val) for val in acts["h2"].squeeze(0).numpy()]
        })

        next_obs, r, term, trunc, _ = env.step(a_orig)
        done = term or trunc
        total_reward += r
        obs = next_obs
        t += 1

    env.close()

    agreement_pct = (agreements / len(frames)) * 100.0 if frames else 100.0

    return jsonify({
        "seed": seed,
        "total_steps": len(frames),
        "total_reward": total_reward,
        "agreement_pct": round(agreement_pct, 2),
        "frames": frames
    })

@app.route("/api/sample_data")
def api_sample_data():
    if not os.path.exists(CSV_PATH):
        return jsonify([])
    import pandas as pd
    df = pd.read_csv(CSV_PATH).head(100)
    return jsonify(df.to_dict(orient="records"))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000, help="Port to serve on")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface")
    args, _ = parser.parse_known_args()

    port = args.port
    print(f"\n[OK] Starting Policy Decompiler Dashboard on http://localhost:{port}")
    app.run(host=args.host, port=port, debug=False)
