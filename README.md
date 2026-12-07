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

## Quick start

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt

python cli.py app                                   # interactive explorer, http://127.0.0.1:8000
python -m pytest tests                              # 79 unit + API tests

python cli.py train-rl configs/<env>.json --seed 1  # train another agent
python benchmark.py --env CartPole-v1 --seed 1      # every method, same protocol -> results/<env>/seed1/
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

## Layout

```
src/                     library
  policy.py, train.py      ReLU MLP policy, REINFORCE (original CartPole demo)
  train_sb3.py             PPO / DQN training with Stable-Baselines3
  envs.py                  environment registry, seed ranges, certified boxes
  decompiler.py            behavioural decision-tree decompiler
  exact_decompiler.py      weight-based decompiler, interval bounds, recompiler
  evaluate.py              shared evaluation protocol and intervals
  baselines.py             hand-written rules and random policy
  disagreement.py          classifying where programs disagree with the network
benchmark.py             every method on one agent -> results/<env>/seed<k>/
analyze.py               baselines + disagreement analysis -> analysis.json
make_report.py           results/SUMMARY.md
cli.py                   all commands (train-rl, benchmark, report, app, ...)
app/server/              explorer backend (Flask): catalog, simulate, live decompile
app/web/                 explorer frontend: index.html, css/, js/ (panels, renderers, replay)
models/<env>/            trained agents (*_s1.pt, *_s2.pt = training seeds 1, 2)
results/<env>/seed<k>/   results.json, analysis.json, programs/*.py, chart
tests/                   unit tests and API tests
web/, demo.py            original CartPole demo dashboard (python cli.py web)
```

## Known limitations

* Certified boxes use assumed velocity limits for CartPole (not enforced by
  the simulator); the benchmark reports how many test states fall outside.
* Exact programs are long (1,650 AST nodes for CartPole, ~9,800 for
  Acrobot). Simplifying one neuron at a time is erratic; on Acrobot the
  decision tree beats it at small sizes. Better simplification is the main
  open problem.
* Training is not always successful: MountainCar agent 1 never reached the
  goal and agent 2 only partly. They are kept on purpose, since decompilation
  must work whatever the network does.
* `train.py` (original REINFORCE demo) does not reproduce its saved
  checkpoint exactly; the SB3 training is reproducible.
