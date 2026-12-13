"""
What the explorer can show: environments, trained agents, saved programs and
benchmark results. Everything is read from the files the research pipeline
writes (models/, results/<env>/seed<k>/), so the app never disagrees with
the reported numbers.
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from typing import Dict, List, Optional

import gymnasium as gym

from .paths import RESULTS, project_path

from agents import load_policy  # noqa: E402  (src/ is on sys.path via .paths)
from baselines import HAND_RULES  # noqa: E402
from envs import REGISTRY, get_spec, split_version  # noqa: E402

# Display order and readable labels for the method families.
METHOD_GROUPS = (
    ("tree", "Decision tree (behavioural imitation)"),
    ("weights certified", "Weights, certified (proven exact)"),
    ("weights empirical", "Weights, empirical folding"),
    ("weights simplified", "Weights, simplified (lossy)"),
    ("baseline", "Baselines"),
)

ENV_INFO = {
    "CartPole-v1": {"title": "CartPole", "goal": "Keep the pole upright by pushing the cart left or right.",
                    "max_steps": 500},
    "Acrobot-v1": {"title": "Acrobot", "goal": "Swing the two-link arm so its tip rises above the line.",
                   "max_steps": 500},
    "MountainCar-v0": {"title": "MountainCar", "goal": "Rock the under-powered car back and forth to reach the flag.",
                       "max_steps": 200},
}

_lock = threading.Lock()


def method_group(method: str) -> str:
    for prefix, _ in METHOD_GROUPS:
        if method.startswith(prefix):
            return prefix
    return "other"


def program_file(method: str) -> str:
    return method.replace(" ", "_").replace("/", "-") + ".py"


def run_dir(env_id: str, seed: int) -> str:
    return os.path.join(RESULTS, env_id, f"seed{seed}")


@lru_cache(maxsize=None)
def env_dims(env_id: str):
    spec = get_spec(env_id)
    env = gym.make(spec.env_id, **spec.env_kwargs)
    dims = env.observation_space.shape[0], int(env.action_space.n)
    env.close()
    return dims


def available_seeds(env_id: str) -> List[int]:
    base = os.path.join(RESULTS, env_id)
    if not os.path.isdir(base):
        return []
    seeds = []
    for name in os.listdir(base):
        if name.startswith("seed") and name[4:].isdigit() and \
                os.path.exists(os.path.join(base, name, "results.json")):
            seeds.append(int(name[4:]))
    return sorted(seeds)


@lru_cache(maxsize=None)
def load_results(env_id: str, seed: int) -> Dict:
    with open(os.path.join(run_dir(env_id, seed), "results.json"), encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_analysis(env_id: str, seed: int) -> Optional[Dict]:
    path = os.path.join(run_dir(env_id, seed), "analysis.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_policies: Dict = {}


def load_agent(env_id: str, seed: int):
    """The trained network for (env, training seed), loaded once."""
    key = (env_id, seed)
    with _lock:
        if key not in _policies:
            n_obs, n_act = env_dims(env_id)
            policy, info = load_policy(project_path(load_results(env_id, seed)["model"]), n_obs, n_act)
            policy.eval()
            _policies[key] = (policy, info)
        return _policies[key]


def saved_program(env_id: str, seed: int, method: str) -> str:
    if method == "baseline hand rule":
        return HAND_RULES[split_version(env_id)[0]][1]
    path = os.path.join(run_dir(env_id, seed), "programs", program_file(method))
    if not os.path.exists(path):
        raise KeyError(f"No saved program {method!r} for {env_id} seed {seed}.")
    with open(path, encoding="utf-8") as f:
        return f.read()


def _metrics(row: Dict) -> Dict:
    keys = ("ast_nodes", "steps_evaluated", "step_agreement_pct", "step_agreement_ci95", "perfect_episodes",
            "perfect_episodes_ci95", "num_episodes", "closed_loop_agreement_pct", "candidate_mean_return",
            "original_mean_return", "worst_episode_agreement_pct")
    return {k: row[k] for k in keys if k in row}


def agent_methods(env_id: str, seed: int) -> List[Dict]:
    """Every program that can be replayed for this agent, with its benchmark metrics."""
    res = load_results(env_id, seed)
    final = res.get("final_test", {})
    out = []
    for row in res["rows"]:
        if not os.path.exists(os.path.join(run_dir(env_id, seed), "programs", program_file(row["method"]))):
            continue
        item = {"method": row["method"], "group": method_group(row["method"]), **_metrics(row)}
        if row["method"] in final:
            item["final_test"] = _metrics(final[row["method"]])
        out.append(item)
    analysis = load_analysis(env_id, seed)
    for b in (analysis or {}).get("baselines", []):
        if b["method"] == "baseline hand rule":
            out.append({"method": b["method"], "group": "baseline", "description": b["description"],
                        **_metrics(b), "final_test": _metrics(b["final_test"])})
    return out


def env_keys() -> List[str]:
    """Every environment the explorer can show: each registered environment,
    followed by retrained versions found as results/<env>_<version>/seed<k>/."""
    keys = []
    for env_id in REGISTRY:
        keys.append(env_id)
        if os.path.isdir(RESULTS):
            for name in sorted(os.listdir(RESULTS)):
                base, version = split_version(name)
                if base == env_id and version and version.startswith("v") and version[1:].isdigit():
                    keys.append(name)
    return [k for k in keys if available_seeds(k)]


def is_known_env(key) -> bool:
    return isinstance(key, str) and key in env_keys()


def catalog() -> Dict:
    envs = []
    for env_id in env_keys():
        spec = get_spec(env_id)
        base, version = split_version(env_id)
        seeds = available_seeds(env_id)
        if not seeds:
            continue
        agents = []
        for s in seeds:
            res = load_results(env_id, s)
            best = res.get("model_info", {}).get("best_eval", {})
            cfg = res.get("model_info", {}).get("config", {})
            agents.append({"seed": s, "eval_return": best.get("mean"), "algo": cfg.get("algo", "").upper(),
                           "hidden_dims": res["hidden_dims"], "model": res["model"]})
        info = dict(ENV_INFO.get(base, {"title": base, "goal": "", "max_steps": 500}))
        if version:
            info["title"] = f"{info['title']} {version}"
            info["goal"] += f" Retrained agents ({version}); see configs/{base}_{version}.json."
        envs.append({
            "id": env_id, "base": base, "version": version, **info,
            "features": spec.feature_names, "actions": spec.action_names,
            "bounds": spec.certified_bounds, "bounds_note": spec.bounds_note,
            "test_seeds": [spec.test_seeds.start, spec.test_seeds.stop],
            "final_test_seeds": [spec.final_test_seeds.start, spec.final_test_seeds.stop],
            "agents": agents,
        })
    return {"environments": envs, "method_groups": [{"id": g, "label": l} for g, l in METHOD_GROUPS]}


def env_results(env_id: str) -> Dict:
    """Benchmark + analysis for every agent of one environment, for tables and charts."""
    agents = []
    for s in available_seeds(env_id):
        res = load_results(env_id, s)
        analysis = load_analysis(env_id, s)
        agents.append({
            "seed": s,
            "eval_return": res.get("model_info", {}).get("best_eval", {}).get("mean"),
            "methods": agent_methods(env_id, s),
            "neurons": next((r.get("neurons") for r in res["rows"] if r["method"] == "weights certified"), None),
            "provenance": res.get("provenance"),
            "baselines": [{k: v for k, v in b.items() if k not in ("code", "episode_agreement_pct")}
                          for b in (analysis or {}).get("baselines", [])],
            "disagreements": None if analysis is None else {
                "base_rates_pct": analysis["base_rates_pct"],
                "definitions": analysis["definitions"],
                "programs": analysis["programs"],
            },
        })
    return {"env": env_id, "agents": agents}
