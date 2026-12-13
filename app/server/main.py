"""
HTTP API and static file server for the Policy Decompilation Explorer.

    python -m app.server.main            # http://127.0.0.1:8000
    python cli.py app                    # same thing

Routes (all JSON):
    GET  /api/catalog                          environments, agents, method groups
    GET  /api/results/<env>                    benchmark + disagreement analysis, every agent
    GET  /api/program?env=&seed=&method=       source of a saved program
    POST /api/decompile  {env, seed, digits, certified}       regenerate code from the weights
    POST /api/episode    {env, seed, game_seed, method | code} network vs program, both games
    POST /api/evaluate   {env, seed, code, episodes}          quick agreement check of any code
    GET  /api/regions?env=&seed=&x=&y=         certified-rules map on a 2D slice

The server only listens on 127.0.0.1: /api/episode and /api/evaluate run Python
code sent by the browser (for the "edit the program" feature), which is safe
for a local research tool but must not be exposed on a network.
"""
from __future__ import annotations

import argparse
import logging
import os
import time

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from . import catalog
from .decompile_live import decompile
from .paths import WEB
from .regions import NotARulesProgram, region_map
from .simulate import ProgramError, play_episode, program_for, quick_evaluate

from envs import get_spec  # noqa: E402

log = logging.getLogger("explorer")
_programs: dict = {}
MAX_QUICK_EPISODES = 50


class BadRequest(ValueError):
    pass


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)

    # -- helpers --------------------------------------------------------------
    def body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise BadRequest("Expected a JSON object.")
        return data

    def env_and_seed(data) -> tuple:
        env_id = data.get("env")
        if not catalog.is_known_env(env_id):
            raise BadRequest(f"Unknown environment {env_id!r}.")
        try:
            seed = int(data.get("seed", 0))
        except (TypeError, ValueError):
            raise BadRequest("seed must be an integer.") from None
        if seed not in catalog.available_seeds(env_id):
            raise BadRequest(f"No trained agent with seed {seed} for {env_id}.")
        return env_id, seed

    def resolve_program(env_id, seed, data):
        _, n_act = catalog.env_dims(env_id)
        if data.get("code"):
            return program_for(str(data["code"]), n_act, _programs), "custom"
        method = data.get("method")
        if not method:
            raise BadRequest("Give either a method name or code.")
        try:
            code = catalog.saved_program(env_id, seed, method)
        except KeyError as e:
            raise BadRequest(str(e)) from None
        return program_for(code, n_act, _programs), method

    @app.errorhandler(BadRequest)
    @app.errorhandler(ProgramError)
    @app.errorhandler(NotARulesProgram)
    def _bad(e):
        return jsonify({"error": str(e)}), 400

    @app.errorhandler(Exception)
    def _fail(e):
        if isinstance(e, HTTPException):  # 404, 405, ... keep their status
            return jsonify({"error": e.description}), e.code
        log.exception("Unhandled error")
        return jsonify({"error": f"Server error: {type(e).__name__}: {e}"}), 500

    # -- API ------------------------------------------------------------------
    @app.get("/api/catalog")
    def api_catalog():
        return jsonify(catalog.catalog())

    @app.get("/api/results/<env_id>")
    def api_results(env_id):
        if not catalog.is_known_env(env_id):
            raise BadRequest(f"Unknown environment {env_id!r}.")
        return jsonify(catalog.env_results(env_id))

    @app.get("/api/program")
    def api_program():
        env_id, seed = env_and_seed(request.args)
        method = request.args.get("method", "")
        try:
            code = catalog.saved_program(env_id, seed, method)
        except KeyError as e:
            raise BadRequest(str(e)) from None
        _, n_act = catalog.env_dims(env_id)
        prog = program_for(code, n_act, _programs)
        return jsonify({"method": method, "code": code, "ast_nodes": prog.ast_nodes, "branching": prog.branching})

    @app.post("/api/decompile")
    def api_decompile():
        data = body()
        env_id, seed = env_and_seed(data)
        digits = data.get("digits")
        if digits is not None:
            try:
                digits = int(digits)
            except (TypeError, ValueError):
                raise BadRequest("digits must be an integer or null.") from None
            if not 1 <= digits <= 12:
                raise BadRequest("digits must be between 1 and 12.")
        policy, _ = catalog.load_agent(env_id, seed)
        return jsonify(decompile(env_id, seed, policy, digits, bool(data.get("certified", True))))

    @app.post("/api/episode")
    def api_episode():
        data = body()
        env_id, seed = env_and_seed(data)
        try:
            game_seed = int(data.get("game_seed", get_spec(env_id).test_seeds.start))
        except (TypeError, ValueError):
            raise BadRequest("game_seed must be an integer.") from None
        if not 0 <= game_seed < 2 ** 31:
            raise BadRequest("game_seed out of range.")
        policy, _ = catalog.load_agent(env_id, seed)
        program, name = resolve_program(env_id, seed, data)
        t0 = time.time()
        try:
            result = play_episode(env_id, policy, program, game_seed)
        except ProgramError:
            raise
        except Exception as e:  # noqa: BLE001  (a user program crashed while playing)
            raise ProgramError(f"The program crashed while playing: {type(e).__name__}: {e}") from None
        result.update(env=env_id, seed=seed, method=name, seconds=round(time.time() - t0, 2))
        return jsonify(result)

    @app.post("/api/evaluate")
    def api_evaluate():
        data = body()
        env_id, seed = env_and_seed(data)
        try:
            episodes = int(data.get("episodes", 20))
        except (TypeError, ValueError):
            raise BadRequest("episodes must be an integer.") from None
        episodes = max(1, min(episodes, MAX_QUICK_EPISODES))
        policy, _ = catalog.load_agent(env_id, seed)
        program, name = resolve_program(env_id, seed, data)
        start = get_spec(env_id).test_seeds.start
        try:
            result = quick_evaluate(env_id, policy, program, list(range(start, start + episodes)))
        except ProgramError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ProgramError(f"The program crashed: {type(e).__name__}: {e}") from None
        result.update(method=name, ast_nodes=program.ast_nodes)
        return jsonify(result)

    @app.get("/api/regions")
    def api_regions():
        env_id, seed = env_and_seed(request.args)
        n_obs, _ = catalog.env_dims(env_id)
        try:
            x_dim = int(request.args.get("x", 0))
            y_dim = int(request.args.get("y", 1))
        except (TypeError, ValueError):
            raise BadRequest("x and y must be feature indices.") from None
        if not (0 <= x_dim < n_obs and 0 <= y_dim < n_obs) or x_dim == y_dim:
            raise BadRequest("x and y must be two different feature indices.")
        return jsonify(region_map(env_id, seed, x_dim, y_dim))

    # -- static frontend ------------------------------------------------------
    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/<path:path>")
    def static_files(path):
        if path.startswith("api/"):
            return jsonify({"error": "Not found"}), 404
        full = os.path.join(WEB, path)
        if not os.path.isfile(full):
            return jsonify({"error": "Not found"}), 404
        return send_from_directory(WEB, path)

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description="Policy Decompilation Explorer")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(f"Policy Decompilation Explorer -> http://127.0.0.1:{a.port}")
    create_app().run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
