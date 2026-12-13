"""Tests for the explorer's HTTP API (app/server), using Flask's test client.

They need the CartPole seed-0 results and model that the repository ships with;
if those are missing the whole module is skipped.
"""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

if not os.path.exists(os.path.join(ROOT, "results", "CartPole-v1", "seed0", "results.json")):
    pytest.skip("CartPole seed-0 benchmark results not present", allow_module_level=True)

from app.server.main import create_app  # noqa: E402

ENV = "CartPole-v1"


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.testing = True
    return app.test_client()


def test_catalog_lists_environments_and_agents(client):
    r = client.get("/api/catalog")
    assert r.status_code == 200
    envs = {e["id"]: e for e in r.get_json()["environments"]}
    assert ENV in envs
    assert 0 in [a["seed"] for a in envs[ENV]["agents"]]


def test_results_have_methods_and_intervals(client):
    r = client.get(f"/api/results/{ENV}")
    assert r.status_code == 200
    agent = next(a for a in r.get_json()["agents"] if a["seed"] == 0)
    methods = {m["method"]: m for m in agent["methods"]}
    cert = methods["weights certified"]
    assert cert["step_agreement_pct"] == 100.0
    lo, hi = cert["step_agreement_ci95"]
    assert lo <= cert["step_agreement_pct"] <= hi


def test_program_source_is_returned(client):
    r = client.get("/api/program", query_string={"env": ENV, "seed": 0, "method": "tree depth 4"})
    assert r.status_code == 200
    data = r.get_json()
    assert "def decompiled_policy(obs):" in data["code"]
    assert data["branching"] is True


def test_episode_certified_program_never_differs(client):
    r = client.post("/api/episode", json={"env": ENV, "seed": 0, "method": "weights certified", "game_seed": 1000})
    assert r.status_code == 200
    data = r.get_json()
    assert data["original"]["disagreements"] == 0
    assert data["program"]["disagreements"] == 0
    assert data["original"]["length"] == len([s for s in data["original"]["steps"] if not s.get("final")])


def test_episode_with_custom_code(client):
    code = "def decompiled_policy(obs):\n    return 1 if obs[2] + obs[3] > 0 else 0\n"
    r = client.post("/api/episode", json={"env": ENV, "seed": 0, "code": code, "game_seed": 1000})
    assert r.status_code == 200
    assert r.get_json()["program"]["length"] > 0


def test_evaluate_reports_agreement(client):
    r = client.post("/api/evaluate", json={"env": ENV, "seed": 0, "method": "weights certified", "episodes": 3})
    assert r.status_code == 200
    data = r.get_json()
    assert data["episodes"] == 3 and data["perfect_episodes"] == 3


def test_decompile_with_rounding(client):
    r = client.post("/api/decompile", json={"env": ENV, "seed": 0, "digits": 3, "certified": True})
    assert r.status_code == 200
    data = r.get_json()
    assert "def decompiled_policy(obs):" in data["code"]
    assert data["neurons"]["switching"] > 0


@pytest.mark.parametrize("path,payload,fragment", [
    ("/api/evaluate", {"env": ENV, "seed": 0, "code": "import os"}, "decompiled_policy"),
    ("/api/evaluate", {"env": ENV, "seed": 0, "code": "def decompiled_policy(obs):\n    return 7"}, "valid actions"),
    ("/api/episode", {"env": "Nope", "seed": 0, "method": "weights certified"}, "Unknown environment"),
    ("/api/episode", {"env": ENV, "seed": 0, "method": "no such method"}, "No saved program"),
    ("/api/decompile", {"env": ENV, "seed": 0, "digits": 99}, "digits"),
])
def test_bad_requests_return_400_with_message(client, path, payload, fragment):
    r = client.post(path, json=payload)
    assert r.status_code == 400
    assert fragment in r.get_json()["error"]


def test_non_json_body_is_rejected(client):
    r = client.post("/api/evaluate", data="not json", content_type="text/plain")
    assert r.status_code == 400


def test_unknown_route_is_404_not_500(client):
    assert client.get("/api/nothing").status_code == 404


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Policy Decompilation Explorer" in r.data
    assert client.get("/js/main.js").status_code == 200


def _has_rules_program():
    return os.path.exists(os.path.join(ROOT, "results", ENV, "seed0", "programs", "weights_certified_rules.py"))


@pytest.mark.skipif(not _has_rules_program(), reason="certified rules program not benchmarked yet")
def test_region_map_matches_saved_rules_and_network(client):
    r = client.get("/api/regions", query_string={"env": ENV, "seed": 0, "x": 2, "y": 3})
    assert r.status_code == 200
    d = r.get_json()
    n = d["grid"] ** 2
    assert len(d["rule"]) == n and len(d["network"]) == n
    # Wherever the program answers with a proven rule, the network agrees.
    assert all(net == rule for rule, net in zip(d["rule"], d["network"]) if rule >= 0)
    assert d["x"]["name"] == "pole_theta" and d["y"]["name"] == "pole_omega"
    assert 0.0 <= d["decided_pct"] <= 100.0


def test_region_map_rejects_bad_axes(client):
    r = client.get("/api/regions", query_string={"env": ENV, "seed": 0, "x": 1, "y": 1})
    assert r.status_code == 400


def test_parse_rules_reads_tree_and_exact_only_programs():
    from app.server.regions import leaf_action, parse_rules
    code = ("def exact_policy(obs):\n    a, b = obs\n    return 0\n\n\n"
            "def decompiled_policy(obs):\n    \"\"\"doc\"\"\"\n    a, b = obs\n"
            "    if a <= -0.5:\n        return 2  # right\n    else:\n"
            "        if b <= 0.25:\n            return exact_policy(obs)\n        else:\n            return 0\n")
    tree = parse_rules(code, ["a", "b"])
    assert leaf_action(tree, [-1.0, 0.0]) == 2
    assert leaf_action(tree, [0.0, 0.0]) is None
    assert leaf_action(tree, [0.0, 1.0]) == 0
    only = "def decompiled_policy(obs):\n    a, b = obs\n    score = a - b\n    return 1 if score > 0 else 0\n"
    assert parse_rules(only, ["a", "b"]) == {"action": None}   # no rules: formula everywhere


def _has_v2():
    return os.path.exists(os.path.join(ROOT, "results", "MountainCar-v0_v2", "seed0", "results.json"))


@pytest.mark.skipif(not _has_v2(), reason="MountainCar v2 results not present")
def test_retrained_version_is_listed_and_playable(client):
    envs = {e["id"]: e for e in client.get("/api/catalog").get_json()["environments"]}
    v2 = envs["MountainCar-v0_v2"]
    assert v2["base"] == "MountainCar-v0" and v2["version"] == "v2" and v2["title"] == "MountainCar v2"
    assert [a["seed"] for a in v2["agents"]] == [0, 1, 2]
    assert "/v2/" in v2["agents"][0]["model"]
    r = client.post("/api/episode", json={"env": "MountainCar-v0_v2", "seed": 1, "game_seed": 1000,
                                          "method": "weights certified"})
    assert r.status_code == 200
    assert client.get("/api/results/MountainCar-v0_v2").status_code == 200


def test_unknown_version_is_rejected(client):
    assert client.get("/api/results/MountainCar-v0_v9").status_code == 400
