# Gymnasium + RL — research log

Technical record of the Gymnasium environment and learning experiments.
Status: shipped learned controller = **DAgger**, 96.0% on 200 scenarios (= ProNav).

## 1. Scope
The project explores alternative models for missile vision and control:
Gymnasium (environment model) and RL algorithms (RLlib). Gymnasium is the
interface, RLlib a consumer; the implementation uses Gymnasium +
Stable-Baselines3 (lighter than Ray). Deliverables: `patriot/rl/env.py`,
`patriot/rl/train_dagger.py`, `patriot/rl/evaluate_rl.py`, `models/dagger_patriot.zip`, `results/eval_dagger.*`.

## 2. MDP
State: missile/target `[x,y,z,vx,vy,vz]`. Transition: `x(k+1)=A x(k)+B u(k)`,
`dt=0.05` (exact ZOH). Episode ends on hit, either ground impact, or 1000 steps.
Observation (12): `R/10km` (3), `V_rel/(1km/s)` (3), `V_c/(1km/s)` (1),
`Omega_LOS` rad/s (3), own altitude/10km (1), own `v_z/(1km/s)` (1). The last
two (INS) were added because without own altitude the agent cannot avoid the
ground (50% of early RL episodes ended underground).
Action: `u = 300a`, `u_z += 9.81`, `||u|| <= 300` (30 G); target `-9.81 m/s^2`.

## 3. Sub-step closest approach
At `dt=0.05` and ~1500 m/s closing, the bodies move ~75 m per sample; sampling
only `k` and `k+1` overestimates the miss. `closest_approach()` computes the
minimum between the two segments and checks the altitudes at that instant (a
fuse cannot fire underground). Effect: ProNav Monte Carlo **20-30% -> 96-100%**
(the low value was a sampling artifact, not a guidance failure).

## 4. Reward
`r = 0.5 (R_prev - R)/100 - 0.2 (1 - cos(V_rel,LOS))[V_c>0] + terminal`.
Intercept (`d<=15m`, both airborne) +300; missile ground -200; target ground
`-50 - 100 min(1, min_range/R0)`; timeout -50. Closing is potential-based;
the alignment term is bounded (unlike `||Omega_LOS||`, which diverges as R->0);
the terminal signal dominates.
**Reward bug (V&V finding):** the first version penalised alignment at every
step, so crashing (-50) was cheaper than flying misaligned for ~150 steps. The
agent learned it: 20/20 crashes at ~5 s, min range 13 km. The fix (bounded
conditional term + dominant terminal) removed the incentive: 0/50 crashes.

## 5. Evaluation protocol
200 paired scenarios (seeds 10000-10199), deterministic actions, 95% Wilson
CI, 2x2 paired table, CSV/JSON/PNG. Policies: Random, ProNav (N=4, 30 G),
learned. `patriot.sim.environment` and the Gym env share dynamics and
initial-condition helpers (consistency test).

## 6. Learning experiments
**Behavior cloning** (300 ProNav episodes, ~64k transitions, 30 epochs,
MSE 7.7e-5): 82% test (85-87% selection). Distribution shift: the student
drifts into states the expert never visited and errors compound.
**DAgger** (3 iterations, 100 student rollouts, ProNav labels the visited
states, aggregate + retrain): BC 85% -> 97% selection after the first
iteration (stable afterwards); **96% test = ProNav** (same 192 hits and same 8
misses). Final model: `models/dagger_patriot.zip`.
On-policy RL from scratch was also tested with a kill-radius curriculum; it
reached a coarse approach (~1.7 km) but not the 15 m fuse, so the
demonstration-based controller is the one shipped.

## 7. Results (200 identical scenarios)
| Policy | Hit rate | 95% CI | Mean return |
|---|---|---|---|
| Random | 0.0% (0/200) | [0.0, 1.9]% | -32.7 |
| ProNav | 96.0% (192/200) | [92.3, 98.0]% | 384.7 |
| BC | 82.0% (164/200) | [76.1, 86.7]% | 332.3 |
| **DAgger** | **96.0%** (192/200) | [92.3, 98.0]% | 384.8 |
Paired DAgger vs ProNav: both hit 192, both miss 8, no scenario where one wins.
BC loses 28 scenarios (the gap DAgger closes).

## 8. Lessons
1. Reward hacking is real: per-step penalties + fixed terminal costs can make early termination optimal.
2. Partial observability breaks safety: own altitude is required to avoid the ground.
3. Sparse terminal rewards are hard for on-policy RL; BC/DAgger are far more sample-efficient.
4. BC's bottleneck is distribution shift; DAgger fixes it in one iteration.
5. Imitation has a ceiling: the learned controller reproduces, not beats, the classical law.

## 9. V&V caveats
- 15 m is a **hit radius**, not a kill radius: `P(hit) != P(kill)` (fuse, lethality, vulnerability not modelled).
- Perfect state information: no sensor noise/latency, seeker FOV, target maneuvers, decoys/EW, salvo, drag/thrust/actuator lag, reliability.
- The 96% is `P(hit | ideal model)`, not an operational `P(kill)`.

## 10. Reproduce
`python run.py env` (conformance + ProNav), `python run.py vv` (V&V),
`python run.py train --iterations 3 --rollout-episodes 100`,
`python run.py eval --episodes 200`, `python run.py test`.
Hyperparameters: `dt=0.05`, `max_steps=1000`, `max_accel=300`, `kill=15`;
policy MLP `[128,128]`, `log_std=-2`; BC 300 eps/30 epochs/lr 1e-3; DAgger
3 iters, 100 rollouts, 10 epochs, lr 3e-4, noise 0.05.

## 11. Next steps
1. Sensor model: radar noise, latency, FOV/gimbal, dropouts (blind spots).
2. Threat model: maneuvering targets, decoys, salvo.
3. Lethality: `P(kill | miss distance)` curve, separate `P(hit)`/`P(kill)`.
4. RL: SAC/TD3 or KL-regularized policy optimization with a success-gated curriculum.

References: Gymnasium (farama.org), Stable-Baselines3, DAgger (Ross 2011), Ng 1999, Zarchan.
