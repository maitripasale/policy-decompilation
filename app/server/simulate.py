"""
Live simulation: the trained network and a decompiled program play the same
game, and every step is recorded for the replay view.

Two games are played from the same start (same game seed):
    original : the network drives; at every state we also ask the program
               what it would do (open-loop agreement).
    program  : the program drives; at every state we also ask the network
               (closed-loop agreement: shows how small mistakes compound).

For the code panel each program call is traced (sys.settrace) to record
which lines ran, and the value of every neuron variable, so the frontend can
highlight the decision path of a tree or the neurons that are off.
"""
from __future__ import annotations

import ast
import re
import sys
from typing import Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch

from envs import get_spec  # noqa: E402
from evaluate import episode_bootstrap_interval, wilson_interval  # noqa: E402
from exact_decompiler import count_ast_nodes  # noqa: E402

NEURON = re.compile(r"^\s*(L\d+_N\d+)\s*=\s*max\(")
FUNC_NAME = "decompiled_policy"
MAX_CODE_CHARS = 2_000_000


class ProgramError(ValueError):
    """The submitted program cannot be used (syntax, wrong signature, runtime error)."""


class Program:
    """A compiled decompiled program plus what the code panel needs to trace it."""

    def __init__(self, code: str, n_actions: int):
        if len(code) > MAX_CODE_CHARS:
            raise ProgramError("Program is too large.")
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise ProgramError(f"Syntax error on line {e.lineno}: {e.msg}") from None
        if not any(isinstance(n, ast.FunctionDef) and n.name == FUNC_NAME for n in tree.body):
            raise ProgramError(f"The program must define `def {FUNC_NAME}(obs):`.")
        ns: Dict = {}
        try:
            exec(compile(code, "<program>", "exec"), ns)
        except Exception as e:  # noqa: BLE001  (report any import-time failure to the user)
            raise ProgramError(f"Program failed to load: {type(e).__name__}: {e}") from None
        self.code, self.fn, self.n_actions = code, ns[FUNC_NAME], n_actions
        self.ast_nodes = count_ast_nodes(code)
        self.branching = any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(tree)) and \
            not code.lstrip().startswith("def decompiled_policy(obs):\n    \"\"\"\n    Decompiled from the policy")
        self.neuron_lines = {m.group(1): i for i, line in enumerate(code.splitlines(), start=1)
                             if (m := NEURON.match(line))}

    def __call__(self, obs) -> int:
        a = self.fn(obs)
        return self._check(a)

    def _check(self, a) -> int:
        try:
            a = int(a)
        except (TypeError, ValueError):
            raise ProgramError(f"The program returned {a!r}; it must return an action number.") from None
        if not 0 <= a < self.n_actions:
            raise ProgramError(f"The program returned action {a}; valid actions are 0..{self.n_actions - 1}.")
        return a

    def traced(self, obs):
        """(action, executed line numbers, lines of neurons that are 0)."""
        code_obj, lines, final = self.fn.__code__, [], {}

        def tracer(frame, event, _arg):
            if frame.f_code is not code_obj:
                return None
            if event == "line":
                lines.append(frame.f_lineno)
            elif event == "return":
                final.update(frame.f_locals)
            return tracer

        old = sys.gettrace()
        sys.settrace(tracer)
        try:
            a = self.fn(obs)
        finally:
            sys.settrace(old)
        off = sorted(line for name, line in self.neuron_lines.items()
                     if name in final and float(final[name]) == 0.0)
        return self._check(a), lines, off


def network_scores(policy, obs) -> np.ndarray:
    with torch.no_grad():
        return policy(torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0))[0].numpy()


def _play(env, game_seed: int, policy, program: Program, trace_program: bool,
          drive_with_program: bool) -> Dict:
    obs, _ = env.reset(seed=int(game_seed))
    steps: List[Dict] = []
    total, done, terminated = 0.0, False, False
    while not done:
        scores = network_scores(policy, obs)
        net_a = int(np.argmax(scores))
        if trace_program:
            prog_a, lines, off = program.traced(obs)
        else:
            prog_a, lines, off = program(obs), None, None
        top2 = np.sort(scores)[-2:]
        step = {"obs": [round(float(v), 6) for v in obs], "net": net_a, "prog": prog_a,
                "scores": [round(float(v), 5) for v in scores], "gap": round(float(top2[1] - top2[0]), 6)}
        if lines is not None and program.branching:
            step["lines"] = sorted(set(lines))
        if off:
            step["off"] = off
        steps.append(step)
        action = prog_a if drive_with_program else net_a
        obs, r, term, trunc, _ = env.step(action)
        total += float(r)
        done = term or trunc
        terminated = bool(term)
    steps.append({"obs": [round(float(v), 6) for v in obs], "final": True})
    agree = sum(s["net"] == s["prog"] for s in steps if "net" in s)
    n = len(steps) - 1
    return {"steps": steps, "return": round(total, 2), "length": n, "terminated": terminated,
            "agreement_pct": round(100.0 * agree / max(n, 1), 3), "disagreements": n - agree}


def play_episode(env_id: str, policy, program: Program, game_seed: int) -> Dict:
    spec = get_spec(env_id)
    env = gym.make(spec.env_id, **spec.env_kwargs)
    try:
        original = _play(env, game_seed, policy, program, trace_program=True, drive_with_program=False)
        driven = _play(env, game_seed, policy, program, trace_program=True, drive_with_program=True)
    finally:
        env.close()
    return {"game_seed": int(game_seed), "original": original, "program": driven,
            "branching": program.branching, "ast_nodes": program.ast_nodes}


def quick_evaluate(env_id: str, policy, program: Program, seeds) -> Dict:
    """Open-loop agreement on the network's own trajectories, plus the program's own return."""
    spec = get_spec(env_id)
    env = gym.make(spec.env_id, **spec.env_kwargs)
    matches, lengths, prog_returns, net_returns = [], [], [], []
    try:
        for seed in seeds:
            ep = _play(env, seed, policy, program, trace_program=False, drive_with_program=False)
            matches.append(ep["length"] - ep["disagreements"])
            lengths.append(ep["length"])
            net_returns.append(ep["return"])
            prog_returns.append(_play(env, seed, policy, program, trace_program=False,
                                      drive_with_program=True)["return"])
    finally:
        env.close()
    perfect = sum(m == n for m, n in zip(matches, lengths))
    return {"episodes": len(lengths), "seeds": [int(seeds[0]), int(seeds[-1]) + 1] if len(seeds) else None,
            "step_agreement_pct": round(100.0 * sum(matches) / max(sum(lengths), 1), 3),
            "step_agreement_ci95": episode_bootstrap_interval(matches, lengths),
            "perfect_episodes": perfect, "perfect_episodes_ci95": wilson_interval(perfect, len(lengths)),
            "program_mean_return": round(float(np.mean(prog_returns)), 2),
            "network_mean_return": round(float(np.mean(net_returns)), 2)}


def program_for(code: str, n_actions: int, cache: Optional[Dict] = None) -> Program:
    if cache is not None and code in cache:
        return cache[code]
    prog = Program(code, n_actions)
    if cache is not None:
        if len(cache) > 64:
            cache.clear()
        cache[code] = prog
    return prog
