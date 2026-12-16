"""
env.py - Gymnasium Environment for SAM Patriot Interception.

Standard Gymnasium wrapper (Farama Foundation) exposing:
- Observation Space ("Vision"): Line-of-Sight kinematics (relative distance,
  relative velocity, closing speed, LOS angular rate).
- Action Space ("Control"): Continuous 3D acceleration command
  u(k) = [ax, ay, az], normalized to [-1, 1]^3 and scaled to +-max_accel.

The environment uses the same discrete-time LTI dynamics as the rest of the
project, so that training, evaluation and V&V share identical scenarios.
"""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from patriot.sim.environment import (
    closest_approach,
    generate_random_target,
    get_lti_matrices,
    initial_missile_state,
)
from patriot.sim.guidance import compute_los

ENV_ID = "PatriotInterception-v0"

# Normalization references (keep observations O(1) for neural networks)
R_REF = 10000.0     # 10 km for the relative position
V_REF = 1000.0      # 1 km/s for the velocities

# Observation channels [0:SENSOR_DIM] come from external measurements and are
# subject to delay/dropout; the remaining INS channels stay current.
SENSOR_DIM = 10

# Per-dimension bounds of the observation space.
# [R/10km (3), V_rel/1km/s (3), V_c/1km/s (1), Omega_LOS rad/s (3),
#  own altitude/10km (1), own vertical speed/1km/s (1)]
# Bounds are wider than the nominal envelope and observations are clipped to
# them, so the space is *guaranteed* to be respected even close to intercept.
OBS_LOW = np.array(
    [-3.0, -3.0, -3.0, -10.0, -10.0, -10.0, -10.0, -20.0, -20.0, -20.0, -1.0, -10.0],
    dtype=np.float32
)
OBS_HIGH = np.array(
    [3.0, 3.0, 3.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 3.0, 10.0],
    dtype=np.float32
)


class PatriotInterceptionEnv(gym.Env):
    """
    Gymnasium Environment for training and benchmarking intelligent guidance
    controllers (e.g. RLlib / Stable-Baselines3) against incoming ballistic threats.

    info dict keys:
        miss_distance   : range at the end of the step (closest approach if hit)
        closest_approach: minimum sub-step distance during the step (m)
        min_range       : minimum distance reached so far in the episode (m)
        hit             : True if the proximity fuse fired (range <= kill_radius)
        is_success      : alias of 'hit' (RLlib convention)
        termination_reason: 'hit' | 'missile_ground' | 'target_ground' | 'timeout'
        step            : current environment step
        sensor_age_steps: steps since the returned measurement was taken
        sensor_held     : True if dropout reused the last valid measurement
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        dt: float = 0.05,
        max_steps: int = 1000,
        max_accel: float = 300.0,
        kill_radius: float = 15.0,
        render_mode=None,
        delay_steps: int = 0,
        dropout_prob: float = 0.0,
    ):
        super().__init__()

        if (
            isinstance(delay_steps, (bool, np.bool_))
            or not isinstance(delay_steps, (int, np.integer))
            or delay_steps < 0
        ):
            raise ValueError("delay_steps must be a non-negative integer.")
        if (
            isinstance(dropout_prob, (bool, np.bool_))
            or not isinstance(dropout_prob, (int, float, np.integer, np.floating))
            or not np.isfinite(dropout_prob)
            or not 0.0 <= dropout_prob <= 1.0
        ):
            raise ValueError("dropout_prob must be a finite number in [0, 1].")

        self.dt = dt
        self.max_steps = max_steps
        self.max_accel = max_accel
        self.kill_radius = kill_radius
        self.render_mode = render_mode
        self.delay_steps = int(delay_steps)
        self.dropout_prob = float(dropout_prob)
        self._observation_buffer = deque(maxlen=self.delay_steps + 1)
        self._observation_step = deque(maxlen=self.delay_steps + 1)
        self._last_valid_observation = None
        self._last_valid_step = 0

        # Discrete-time LTI dynamics matrices: x(k+1) = A*x(k) + B*u(k)
        self.A, self.B = get_lti_matrices(self.dt)

        # -------------------------------------------------------------
        # Action Space: Normalized 3D command in [-1, 1]^3
        # Scaled to [-max_accel, max_accel] (m/s^2) during step()
        # -------------------------------------------------------------
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )

        # -------------------------------------------------------------
        # Observation Space ("Vision" / Radar relative telemetry + INS):
        # [0:3]   Normalized relative position R_vec / 10000.0 (m -> 10km)
        # [3:6]   Normalized relative velocity V_rel / 1000.0 (m/s -> 1km/s)
        # [6]     Normalized closing velocity V_c / 1000.0
        # [7:10]  LOS angular rate vector Omega_LOS (rad/s, clipped)
        # [10]    Own altitude z_m / 10000.0  (INS, needed to avoid the ground)
        # [11]    Own vertical speed v_z,m / 1000.0
        # -------------------------------------------------------------
        self.observation_space = spaces.Box(
            low=OBS_LOW,
            high=OBS_HIGH,
            shape=(12,),
            dtype=np.float32
        )

        # State tracking
        self.missile_state = None
        self.target_state = None
        self.current_step = 0
        self.prev_range = 0.0
        self.initial_range = 1.0
        self.min_range = np.inf

    def set_kill_radius(self, radius: float) -> None:
        """Change the proximity-fuse radius (used by the training curriculum)."""
        self.kill_radius = float(radius)

    def _get_obs(self, los) -> np.ndarray:
        obs = np.array([
            los.r_vec[0] / R_REF,
            los.r_vec[1] / R_REF,
            los.r_vec[2] / R_REF,
            los.v_rel[0] / V_REF,
            los.v_rel[1] / V_REF,
            los.v_rel[2] / V_REF,
            los.v_closing / V_REF,
            los.omega_los[0],
            los.omega_los[1],
            los.omega_los[2],
            self.missile_state[2] / R_REF,   # own altitude (INS)
            self.missile_state[5] / V_REF,   # own vertical speed (INS)
        ], dtype=np.float32)

        # Safety net: keep the observation strictly inside the declared space
        # (Omega_LOS diverges as R -> 0, which would otherwise break training).
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _apply_sensor_faults(self, obs: np.ndarray) -> tuple[np.ndarray, int, bool]:
        """
        Returns (observation, age_steps, held).

        Delay and dropout apply only to the external measurement channels
        [0:SENSOR_DIM]; the own-ship INS channels stay current. age_steps is how
        many simulation steps have elapsed since the returned measurement was
        actually taken. Holding the last value during dropout silently produces
        arbitrarily old data, so the fault is reported through info instead of
        being invisible to the experiment.
        """
        measured = obs[:SENSOR_DIM]
        self._observation_buffer.append(measured.copy())
        self._observation_step.append(self.current_step)

        if self.dropout_prob > 0.0 and self.np_random.random() < self.dropout_prob:
            sensor_part = self._last_valid_observation.copy()
            age_steps = self.current_step - self._last_valid_step
            held = True
        else:
            sensor_part = self._observation_buffer[0].copy()
            delayed_step = self._observation_step[0]
            self._last_valid_observation = sensor_part.copy()
            self._last_valid_step = delayed_step
            age_steps = self.current_step - delayed_step
            held = False

        return np.concatenate([sensor_part, obs[SENSOR_DIM:]]), age_steps, held

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 1. Spawn incoming target threat (12-18 km, diving towards origin)
        self.target_state = generate_random_target(
            min_range=12000.0,
            max_range=18000.0,
            max_altitude=15000.0,
            rng=self.np_random
        )

        # 2. Orient initial missile launcher towards target azimuth
        self.missile_state = initial_missile_state(self.target_state)

        self.current_step = 0
        los = compute_los(self.target_state, self.missile_state)
        self.prev_range = los.range
        self.initial_range = los.range
        self.min_range = los.range

        obs = self._get_obs(los)
        self._observation_buffer = deque(
            (obs[:SENSOR_DIM].copy() for _ in range(self.delay_steps + 1)),
            maxlen=self.delay_steps + 1,
        )
        self._observation_step = deque(
            (0 for _ in range(self.delay_steps + 1)),
            maxlen=self.delay_steps + 1,
        )
        self._last_valid_observation = obs[:SENSOR_DIM].copy()
        self._last_valid_step = 0
        info = {
            "initial_range": los.range,
            "target_pos": self.target_state[:3].copy(),
            "sensor_age_steps": 0,
            "sensor_held": False,
        }
        return obs, info

    def step(self, action: np.ndarray):
        if self.missile_state is None or self.target_state is None:
            raise RuntimeError("Call reset() before step().")

        self.current_step += 1

        # Scale normalized action [-1, 1] to acceleration [m/s^2]
        u = np.asarray(action, dtype=np.float64)
        if u.shape != (3,):
            raise ValueError(f"action must have shape (3,), got {u.shape}")
        u = np.clip(u, -1.0, 1.0) * self.max_accel

        # Gravity trim (+9.81 on z): the action represents the maneuvering
        # acceleration, the autopilot cancels gravity. Total magnitude is then
        # saturated at max_accel (30 G structural limit).
        u[2] += 9.81
        accel_mag = np.linalg.norm(u)
        if accel_mag > self.max_accel:
            u *= self.max_accel / accel_mag

        # Propagate dynamics via discrete LTI matrices: x(k+1) = A*x(k) + B*u(k)
        u_target = np.array([0.0, 0.0, -9.81])
        prev_missile = self.missile_state
        prev_target = self.target_state

        self.target_state = self.A @ prev_target + self.B @ u_target
        self.missile_state = self.A @ prev_missile + self.B @ u

        # Sub-step continuous closest approach (dt = 0.05 s means ~75 m of
        # relative motion per sample: sampling only at k+1 would miss the hit).
        d_min, t_min = closest_approach(
            prev_missile[:3], self.missile_state[:3],
            prev_target[:3], self.target_state[:3]
        )

        los = compute_los(self.target_state, self.missile_state)
        current_range = los.range
        self.min_range = min(self.min_range, d_min, current_range)

        # Reward formulation:
        # 1. Closing reward: potential-based shaping. Scaled down so that the
        #    terminal intercept signal dominates the return.
        reward = 0.5 * (self.prev_range - current_range) / 100.0
        # 2. Collision-course alignment: small bounded penalty, applied only
        #    while closing. It cannot be "avoided" by terminating early: the
        #    crash penalty (-200) is much larger than the maximum accumulated
        #    alignment penalty over a realistic engagement (< ~120).
        v_rel_norm = float(np.linalg.norm(los.v_rel))
        cos_align = los.v_closing / max(v_rel_norm, 1e-6)
        if los.v_closing > 0.0:
            reward -= 0.2 * (1.0 - cos_align)

        terminated = False
        truncated = False
        hit = False
        termination_reason = None

        # Altitudes at the closest-approach instant: a proximity fuse cannot
        # fire after either body has already impacted the ground.
        z_target_cpa = prev_target[2] + t_min * (self.target_state[2] - prev_target[2])
        z_missile_cpa = prev_missile[2] + t_min * (self.missile_state[2] - prev_missile[2])

        # Termination: successful intercept
        if d_min <= self.kill_radius and z_target_cpa > 0.0 and z_missile_cpa > 0.0:
            terminated = True
            hit = True
            termination_reason = "hit"
            reward += 300.0

        # Termination: missile impacted the ground (invalid for the agent)
        elif self.missile_state[2] <= 0.0:
            terminated = True
            termination_reason = "missile_ground"
            reward -= 200.0

        # Termination: target hit the ground before being intercepted
        elif self.target_state[2] <= 0.0:
            terminated = True
            termination_reason = "target_ground"
            # The closer the interceptor got, the smaller the failure penalty
            # (gradient on the terminal miss instead of a flat -50).
            miss_ratio = min(1.0, self.min_range / max(self.initial_range, 1.0))
            reward -= 50.0 + 100.0 * miss_ratio

        # Truncation: time horizon exceeded
        elif self.current_step >= self.max_steps:
            truncated = True
            termination_reason = "timeout"
            reward -= 50.0

        self.prev_range = current_range
        obs, sensor_age_steps, sensor_held = self._apply_sensor_faults(self._get_obs(los))
        info = {
            "miss_distance": d_min if hit else current_range,
            "closest_approach": d_min,
            "min_range": self.min_range,
            "hit": hit,
            "is_success": hit,
            "termination_reason": termination_reason,
            "step": self.current_step,
            "sensor_age_steps": sensor_age_steps,
            "sensor_held": sensor_held,
        }

        return obs, float(reward), terminated, truncated, info


# Register the environment so that it can be instantiated with gym.make()
# (and consumed by RLlib / Stable-Baselines3 through the standard registry).
if ENV_ID not in gym.registry:
    gym.register(
        id=ENV_ID,
        entry_point="patriot.rl.env:PatriotInterceptionEnv",
        max_episode_steps=1000,
    )


if __name__ == '__main__':
    from pathlib import Path

    from gymnasium.utils.env_checker import check_env

    print("Checking Gymnasium Environment conformance...")
    env = gym.make(ENV_ID)
    check_env(env.unwrapped)
    print("Environment adheres strictly to Gymnasium standard!\n")

    from stable_baselines3 import PPO

    model_path = Path(__file__).resolve().parents[2] / "models" / "dagger_patriot.zip"
    print(f"Baseline benchmark: learned controller ({model_path.name})")
    model = PPO.load(str(model_path), device="cpu")

    n_episodes = 10
    hits, returns, misses, steps_used = [], [], [], []

    for seed in range(n_episodes):
        obs, info = env.reset(seed=seed)
        total_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        hits.append(info['hit'])
        returns.append(total_reward)
        misses.append(info['miss_distance'])
        steps_used.append(info['step'])
        print(
            f"  seed {seed:2d} | steps {info['step']:3d} | hit {str(info['hit']):5s} "
            f"| miss {info['miss_distance']:7.2f} m | return {total_reward:7.2f}"
        )

    print("-" * 70)
    print(f"Success rate (learned baseline): {100.0 * np.mean(hits):.1f}% "
          f"({sum(hits)}/{n_episodes})")
    print(f"Mean return:                    {np.mean(returns):.2f}")
    print(f"Mean flight time:               {np.mean(steps_used) * env.unwrapped.dt:.2f} s")
    print("=" * 70)
    env.close()
