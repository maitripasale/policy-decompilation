# Policy Decompilation

Turns a trained reinforcement-learning policy (a small ReLU neural network)
into readable Python code, recompiles that code back into a network, and
measures how faithfully each step preserves the original behaviour.

## Two kinds of decompiler

| | Behavioural (`src/decompiler.py`) | Mechanistic (`src/exact_decompiler.py`) |
|---|---|---|
| Input | (state, action) pairs from rollouts | The network's weights |
| Method | Fit a decision tree (VIPER-style imitation) | Classify each ReLU neuron as dead / always-on / switching, fold the first two away, emit the rest as code |
| Faithfulness | Approximate | Exact by construction (certified mode: on a whole input box) |
| Size | Small | Large; shrink with measured, lossy simplification |

**Certified mode.** Interval bound propagation proves a neuron is dead or
always on for *every* input in a box (for CartPole, the box comes from the
termination limits plus assumed velocity limits, see `src/envs.py`). Only
proven neurons are folded, so the program equals the network on the whole
box, not just on states seen during decompilation. Empirical mode (folding
by what was observed) is smaller but can fail on unseen states: on CartPole
one neuron that was always ON in training rollouts switches OFF when the cart
goes further left than training ever did.

## Quick start

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt
python benchmark.py --env CartPole-v1      # all methods, same protocol -> results/
python -m pytest tests                     # unit tests
python cli.py web                          # demo dashboard at http://localhost:5000
```

## Evaluation protocol (`src/evaluate.py`)

Decompile from training seeds 500-529, evaluate on unseen seeds 1000-1099.

* **Step agreement** - candidate action equals the original's on the original's trajectories.
* **Perfect episodes** - episodes with 100% agreement (pass condition: 100/100).
* **Closed loop** - the candidate plays by itself; reports its return and how
  often the original would agree on the candidate's own states (compounding errors).
* **Program size** - AST node count.

## Results across environments

Full tables: `results/SUMMARY.md` (regenerate with `python cli.py report`).

| Environment | Agent | Best decision tree | Weights, certified |
|---|---|---|---|
| CartPole-v1 | PPO, 16x8 | 92.78%, 0/100 perfect | **100.000%, 100/100** |
| CartPole-v1 | REINFORCE, 16x8 (original demo) | 96.98%, 0/100 | **100.000%, 100/100** |
| Acrobot-v1 | DQN, 32x32 | 94.66%, 2/100 | **100.000%, 100/100** |
| MountainCar-v0 | DQN, 32x32 | 97.75%, 22/100 | **100.000%, 100/100** |

Training is reproducible: `python cli.py train-rl configs/<env>.json` retrains
the exact same weights (verified bit-for-bit for MountainCar). MountainCar
needs fixed input rescaling to learn with a small network; the rescaling is
folded into the first layer so decompiled code uses raw units. DQN on
MountainCar is fragile: the same config run for 300k steps instead of 150k
(which changes the exploration schedule) never reached the goal.

Open problem: on every environment the exact program is long, and the
current simplifier (linearising one neuron at a time) is erratic; on Acrobot
the decision tree beats it at small program sizes.

## CartPole-v1 results (original demo model)

See `results/CartPole-v1/results.json` and `size_vs_agreement.png`.

| Method | AST nodes | Step agreement | Perfect episodes |
|---|---|---|---|
| Decision tree, depth 4 | 115 | 96.02% | 0/100 |
| Decision tree, depth 6 | 191 | 96.98% | 0/100 |
| Weights, empirical folding | 1354 | 99.964% | 98/100 |
| **Weights, certified folding** | 1640 | **100.000%** | **100/100** |
| Weights, certified, 3-digit coefficients | 1640 | 99.975% | 88/100 |
| Weights, simplified to 4 neurons | 236 | 98.93% | 14/100 |
| Weights, simplified to 0 neurons (one linear rule) | 60 | 95.96% | 0/100 |

At every program size the weight-based programs agree with the original more
than the decision trees do (`size_vs_agreement.png`). The smallest one is a
single linear rule read off the weights:

```python
score = 0.0344*cart_x + 0.166*cart_v + 0.426*pole_theta + 1.6*pole_omega - 0.0256
return 1 if score > 0 else 0
```

Linearising individual neurons is a crude simplifier (perfect episodes are
not monotonic along the curve, and removing the first two neurons makes the
program larger). Better simplification is the main open problem.

## Layout

```
src/policy.py            ReLU MLP policy
src/train.py             REINFORCE training (CartPole)
src/tracer.py            rollouts + hidden activations
src/correlations.py      neuron co-activation analysis
src/decompiler.py        behavioural decision-tree decompiler
src/recompiler.py        tree -> hand-wired network
src/exact_decompiler.py  weight-based decompiler, interval bounds, recompiler
src/evaluate.py          shared evaluation protocol
src/envs.py              benchmark environment registry
src/verify.py            original round-trip check (tree)
benchmark.py             runs every method on one environment
cli.py, demo.py, web/    demo pipeline and dashboard
```

## Known limitations

* Only CartPole is registered so far; MountainCar, Acrobot and MiniGrid are next.
* Velocity bounds in the CartPole certified box are assumptions, not limits
  enforced by the simulator; the benchmark reports how many test states fall outside.
* Certified exactness needs full-precision coefficients; rounding is lossy.
* `train.py` does not reproduce the saved checkpoint exactly (it needed an
  extra fine-tuning pass that was not recorded).
