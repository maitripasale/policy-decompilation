# Policy Decompilation

Turns a trained reinforcement-learning policy (a small ReLU neural network)
into readable Python code, proves when that code is exactly the network,
and measures how faithful every shorter version is.

![Explorer](docs/explorer.jpg)

## Two kinds of decompiler

| | Behavioural (`src/decompiler.py`) | Mechanistic (`src/exact_decompiler.py`) |
|---|---|---|
| Input | (state, action) pairs from rollouts | The network's weights |
| Method | Fit a decision tree (VIPER-style imitation) | Classify each ReLU neuron as dead / always-on / switching, fold the first two away, emit the rest as code |
| Faithfulness | Approximate | Exact by construction (certified mode: on a whole input box) |
| Size | Small | Large; shrink with measured, lossy rounding or simplification |

**Certified mode.** Interval bound propagation proves a neuron is dead or
always on for *every* input in a box (from the environment's limits, see
`src/envs.py`). Only proven neurons are folded, so the program equals the
network on the whole box, not just on states seen during decompilation.
Empirical mode (folding by what was observed) is smaller but can fail on
unseen states.

**Compact certified mode** (`src/compact_decompiler.py`). Two additions that
keep the same whole-box guarantee:

* *Tighter bounds.* Backward linear relaxation (CROWN-style), intersected with
  the interval bounds so it is never looser, proves more neurons dead or
  always on. A proven neuron is only inlined when that makes the code shorter.
  Method `weights certified tight`.
* *Certified rules.* The box is split into regions; wherever the bounds prove
  one action beats every other by a margin on the whole region, the program
  answers `return action` in one line, and everywhere else it calls the exact
  formula. Method `weights certified rules`. Splitting only into regions with
  their own formulas was tried first and made CartPole's code 40x longer,
  because every region still needed almost every neuron.

## Quick start

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt

python cli.py app                                   # interactive explorer, http://127.0.0.1:8000
python -m pytest tests                              # 104 unit + API tests

python cli.py train-rl configs/<env>.json --seed 1  # train another agent
python benchmark.py --env CartPole-v1 --seed 1      # every method, same protocol -> results/<env>/seed1/
python benchmark.py --env MountainCar-v0 --seed 1 --version v2   # retrained models/<env>/v2/ -> results/<env>_v2/
python analyze.py   --env CartPole-v1 --seed 1      # baselines + where programs fail -> analysis.json
python cli.py report                                # results/SUMMARY.md
```

## The explorer app (`python cli.py app`)

A Flask backend that loads the real trained networks, and a plain
HTML/CSS/JS frontend (ES modules, no build step). It shows:

* **Replay.** The network and a decompiled program play the same game side by
  side (CartPole, MountainCar, Acrobot). Red ticks on the timeline mark the
  steps where they would choose differently. The code panel highlights the
  lines that ran at the current step and dims neurons that are off.
* **Results.** Every method on every agent, with 95% intervals and the
  pooled held-out final test. Click a cell to replay that program.
* **Size vs faithfulness.** Program size (AST nodes) against agreement.
* **Region map.** Where the certified rules program answers with a proven
  one-line rule and where it uses the exact formula, on any two features
  (the others held at their median), with the states the agent visits.
* **Where programs fail.** Which situations a program's mistakes concentrate in.
* **Rounding & editing.** Regenerate the exact program with fewer digits, or
  edit any program by hand, then check it against the real network on 20
  games or play it.

The server listens on 127.0.0.1 only, because the editor runs Python code sent
from the browser. API routes are listed in `app/server/main.py`.

## Evaluation protocol (`src/evaluate.py`)

| Seeds | Used for |
|---|---|
| 0, 1, 2 | training three independent agents per environment |
| 500–529 | decompiling (rollouts, trees, empirical folding) |
| 1000–1099 | test: every number in the tables |
| 2000–2019 | evaluating agents during training |
| 3000–3099 | held-out final test, run once for the main methods |

* **Step agreement**: the candidate's action equals the network's on the
  network's own trajectories. 95% interval: episode-level bootstrap.
* **Perfect episodes**: episodes with 100% agreement. 95% Wilson interval.
* **Closed loop**: the candidate plays by itself; its return and how often
  the network would agree on the candidate's own states.
* **Program size**: AST node count.
* **Provenance**: every results.json records the git commit, any uncommitted
  changes, and library versions.

## Results (3 agents per environment)

Full tables: `results/SUMMARY.md`. Pooled held-out final test (300 games):

| Environment | Best decision tree (depth 8) | Weights, certified | Hand-written rule |
|---|---|---|---|
| CartPole-v1 (PPO 16x8) | 93.20%, 0/300 perfect | **100.00%, 300/300** | 85.33%, 0/300 |
| Acrobot-v1 (DQN 32x32) | 94.84%, 28/300 | **100.00%, 300/300** | 13.10%, 0/300 |
| MountainCar-v0 (DQN 32x32) | 61.34%, 16/300 | **99.95%, 274/300** | 60.98%, 0/300 |

What the numbers say:

* **Certified code is exact.** It matches the network on every step for all
  CartPole and Acrobot agents and MountainCar agent 0. The MountainCar agent
  1 and 2 misses (35 steps) are all *float32 ties*: the network's two best
  outputs are equal in 32-bit floats, so it picks the first index, while the
  program computes in 64-bit. It is a precision artefact, not a decompilation error.
* **Trees never reach exactness.** Their mistakes are 4.6–5.6 times more
  common at close calls (the 10% of steps where the network was least sure)
  on CartPole and Acrobot.
* **Rounding is lossy where it matters.** 4 significant digits keeps 56–89 of
  100 CartPole games perfect, and 3 digits keeps 1–25. Almost every rounding
  error is a close call.
* **Baselines.** One-line rules written before any result was seen reach
  ~86% agreement on CartPole and fail completely on Acrobot. A random policy
  reaches ~50% (CartPole) / ~33% (3 actions).

**Tighter bounds and certified rules** (test seeds; both stay exact):

| Environment | Exact formula, AST nodes (interval -> tighter bounds) | Visited states decided by a one-line rule |
|---|---|---|
| CartPole-v1 | 1,650 -> 1,650 (no change) | 30–50% |
| Acrobot-v1 | ~9,800 -> ~9,800 (no change) | 3–9% |
| MountainCar-v0 | 6,473 / 5,592 / 2,692 -> 2,930 / 3,689 / 750 (34–72% shorter) | 65–96% |
| MountainCar-v0 v2 | 7,623 / 2,022 / 4,521 -> 7,033 / 767 / 4,521 | 96–99% |

Tighter bounds help where neurons are far from switching over the whole box
(MountainCar's 2D box); on CartPole and Acrobot every neuron still switches.
The rules program is longer in total (rules plus the formula), but most
visited states are answered by a single proven rule.

**MountainCar retrained (v2).** Same 32x32 network and RL Zoo settings, 400k
steps instead of 150k, exploration over the first 100k steps; settings fixed
before training and all three seeds reported (`configs/MountainCar-v0_v2.json`).
All three agents now reach the flag (test return -109 / -133 / -102, v1:
-138 / -200 / -185), and certified code matches 300/300 held-out games (v1:
274/300). v1 is kept unchanged in `results/MountainCar-v0/`; v2 is in
`results/MountainCar-v0_v2/`. The explorer shows both (tabs "MountainCar" and
"MountainCar v2"): any `results/<env>_v<k>/seed<n>/` folder appears as its own tab.

## Layout

```
src/                     library
  policy.py, train.py      ReLU MLP policy, REINFORCE (original CartPole demo)
  train_sb3.py             PPO / DQN training with Stable-Baselines3
  envs.py                  environment registry, seed ranges, certified boxes
  decompiler.py            behavioural decision-tree decompiler
  exact_decompiler.py      weight-based decompiler, interval bounds, recompiler
  compact_decompiler.py    tighter (linear) bounds and certified rules
  evaluate.py              shared evaluation protocol and intervals
  baselines.py             hand-written rules and random policy
  disagreement.py          classifying where programs disagree with the network
benchmark.py             every method on one agent -> results/<env>/seed<k>/
analyze.py               baselines + disagreement analysis -> analysis.json
make_report.py           results/SUMMARY.md
cli.py                   all commands (train-rl, benchmark, report, app, ...)
app/server/              explorer backend (Flask): catalog, simulate, live decompile, region map
app/web/                 explorer frontend: index.html, css/, js/ (panels, renderers, replay)
models/<env>/            trained agents (*_s1.pt, *_s2.pt = training seeds 1, 2; v2/ = retrained)
results/<env>/seed<k>/   results.json, analysis.json, programs/*.py, chart
tests/                   unit tests and API tests
web/, demo.py            original CartPole demo dashboard (python cli.py web)
```

## Known limitations

* Certified boxes use assumed velocity limits for CartPole (not enforced by
  the simulator); the benchmark reports how many test states fall outside.
* Exact programs are long (1,650 AST nodes for CartPole, ~9,800 for
  Acrobot), and for these two that is close to the minimum for an exact
  program: even when certifying only the range of states the agent visits
  (no margin), 22-24 of 24 CartPole neurons and 51-64 of 64 Acrobot neurons
  still switch, and no neuron is fixed across the regions the certified rules
  leave to the formula. Shorter code for them needs either a lossy step or
  networks trained to be sparse. Certified rules cover few Acrobot states
  (6 inputs). Simplifying one neuron at a time is
  erratic; on Acrobot the decision tree beats it at small sizes. Better
  simplification is the main open problem.
* MountainCar v1 agent 1 never reached the goal and agent 2 only partly. The
  v2 retrain fixes this, but DQN training on MountainCar stays bumpy (the
  best checkpoint is chosen on the training-evaluation seeds).
* `train.py` (original REINFORCE demo) does not reproduce its saved
  checkpoint exactly; the SB3 training is reproducible.
