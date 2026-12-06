# sam-patriot-simulator
My 3D interception simulator for a Patriot-style surface-to-air missile, with
classical ProNav and learned guidance, plus a verification & validation suite.

## Setup
```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only
```

## Quick start
```bash
python run.py all        # conformance + V&V + tests (fast)
python run.py sim        # 3D ProNav demo
python run.py env        # Gymnasium conformance + ProNav baseline
python run.py vv         # V&V report
python run.py train      # DAgger training
python run.py eval       # paired evaluation
python run.py test       # unit tests
```

On Windows, `run.cmd all` works as well; with no arguments, `run.cmd` opens an
interactive menu (press Enter after a command to return to the menu). The
launcher changes to the project root automatically, so it can be called from
any directory. Arguments are forwarded to the underlying command:
```bash
python run.py train --iterations 3 --rollout-episodes 100
python run.py eval --episodes 200
python run.py vv --monte-carlo 200
```

## Layout
```
patriot/sim/        physics, guidance, 3D visualization
patriot/rl/         Gymnasium environment, DAgger training, evaluation
patriot/vv/         verification & validation engine
patriot/cli.py      single command-line entry point
run.py / run.cmd    launchers (work from any directory)
tests/              unit, conformance and consistency tests
models/             trained policies
results/            evaluation outputs (CSV, JSON, PNG)
research/           design notes and the Gymnasium/RL log
```

Each package directory has an `__init__.py` (package marker) so that imports like
`from patriot.sim.environment import ...` and `unittest discover` work. There is no
`__main__.py`: `run.py` / `run.cmd` are the only entry points.

## Components
- `patriot/sim/environment.py` — discrete-time LTI dynamics `x(k+1) = A x(k) + B u(k)`, ballistic target generator, closed-loop ProNav simulation with sub-step closest-approach detection.
- `patriot/sim/guidance.py` — 3D Line-of-Sight kinematics and Proportional Navigation law.
- `patriot/sim/visualization.py` — 3D Matplotlib animation.
- `patriot/sim/demo.py` — ProNav interception demo with animation.
- `patriot/rl/env.py` — Gymnasium environment (`PatriotInterception-v0`):
  - **Observation (12 dims)**: relative position, relative velocity, closing velocity, LOS angular rate, own altitude and vertical speed (INS).
  - **Action (3 dims)**: normalized 3D acceleration in `[-1, 1]^3`, scaled to ±30 G.
  - **Reward**: closing + bounded collision-course alignment shaping, +300 intercept, −200 missile ground, −50/−150 target ground (proportional to the miss distance).
- `patriot/vv/engine.py` — V&V: reachability/stability analysis + Monte Carlo campaign.
- `patriot/rl/train_dagger.py` — DAgger: student rollouts labelled by ProNav, dataset aggregation and actor retraining.
- `patriot/rl/evaluate_rl.py` — paired comparison on identical scenarios (Random / ProNav / learned).
- `tests/test_guidance.py`, `tests/test_env.py` — unit, conformance and consistency tests.
- `research/Gymnasium and RL.md` — technical log of the Gymnasium + RL work (design, experiments, results, failure analysis).

## Learned guidance
The learned controller is trained by imitation of the ProNav expert.

Plain behavior cloning (BC) suffers from **distribution shift**: the student drifts
into states the expert never visited, and its errors compound. DAgger fixes this by
letting the **student** fly, asking ProNav for the correct action on the states the
student actually visits, aggregating the dataset and retraining the actor.

```bash
python run.py train --iterations 3 --rollout-episodes 100
python run.py eval --episodes 200      # uses models/dagger_patriot.zip
```

The initial BC stage reaches 85% on the selection set; one DAgger iteration brings it
to 97%. The best checkpoint is shipped (`models/dagger_patriot.zip`).

### Results on 200 identical scenarios
| Policy | Hit rate | 95% CI | Mean return |
|---|---|---|---|
| Random | 0.0% (0/200) | [0.0, 1.9]% | −32.7 |
| ProNav | 96.0% (192/200) | [92.3, 98.0]% | 384.7 |
| BC (initial stage) | 82.0% (164/200) | [76.1, 86.7]% | 332.3 |
| **DAgger** | **96.0%** (192/200) | [92.3, 98.0]% | 384.8 |

Paired DAgger vs ProNav: both hit 192 scenarios, both miss 8, and there is no scenario
where one wins. The learned controller reproduces the classical law; it does not exceed
it. BC alone loses 28 scenarios, which is exactly the distribution-shift error fixed by
DAgger. The BC model and its evaluation are kept in `models/bc_patriot.zip` and
`results/eval_bc.*` as the comparison baseline.

### Note on the reward
An earlier version of the reward applied the alignment penalty at every step. This made
early ground impact cheaper than flying misaligned for a long time (a perverse incentive).
The current reward:
- keeps the closing shaping (0.5×) and applies the alignment penalty only while closing (0.2×, bounded);
- makes the terminal signal dominate (+300 hit, −200 missile ground);
- scales the target-ground penalty with the miss distance (−50 − 100·min_range/R0).

The alignment term is bounded, unlike `||Omega_LOS||`, which diverges as range → 0.

## Advanced
The `run.py` launcher is a thin wrapper around the package modules; developers can
still invoke them with `python -m ...` from the project root.
