import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from patriot.sim.environment import (
    generate_random_target,
    initial_missile_state,
    simulate_interception,
)
from patriot.sim.guidance import compute_los, compute_pronav_acceleration
from patriot.rl.env import ENV_ID, PatriotInterceptionEnv


class TestPatriotEnv(unittest.TestCase):

    def test_gymnasium_conformance(self):
        """Official Farama checker: the env respects the Gymnasium API."""
        env = gym.make(ENV_ID)
        check_env(env.unwrapped)
        env.close()

    def test_environment_is_registered(self):
        """The env can be created through the standard registry (RLlib/SB3)."""
        self.assertIn(ENV_ID, gym.registry)
        env = gym.make(ENV_ID)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (12,))
        self.assertIn("initial_range", info)
        env.close()

    def test_reset_is_deterministic(self):
        """reset(seed) must reproduce the same engagement (V&V repeatability)."""
        env = PatriotInterceptionEnv()
        obs_1, info_1 = env.reset(seed=42)
        obs_2, info_2 = env.reset(seed=42)
        np.testing.assert_allclose(obs_1, obs_2)
        np.testing.assert_allclose(info_1["target_pos"], info_2["target_pos"])

    def test_observations_always_inside_space(self):
        """Even under random (out-of-envelope) control, obs stays bounded."""
        env = PatriotInterceptionEnv()
        env.reset(seed=3)
        for _ in range(500):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            self.assertTrue(np.all(obs >= env.observation_space.low))
            self.assertTrue(np.all(obs <= env.observation_space.high))
            if terminated or truncated:
                env.reset(seed=3)

    def test_missile_ground_impact_terminates_episode(self):
        """A missile diving into the ground must end the episode as a failure."""
        env = PatriotInterceptionEnv()
        env.reset(seed=0)
        terminated = truncated = False
        info = {}
        for _ in range(env.max_steps):
            _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0, -1.0]))
            if terminated or truncated:
                break
        self.assertTrue(terminated or truncated)
        self.assertFalse(truncated)
        self.assertFalse(info["hit"])
        self.assertLessEqual(float(env.missile_state[2]), 0.0)

    def test_matches_classical_simulator(self):
        """The Gymnasium wrapper and the ProNav simulator must agree on the
        same scenario (same dynamics, same hit/miss outcome)."""
        rng = np.random.default_rng(2024)
        env = PatriotInterceptionEnv()

        for _ in range(3):
            target_x0 = generate_random_target(
                max_range=18000.0, min_range=12000.0,
                max_altitude=15000.0, rng=rng
            )

            _, _, _, hit_sim, min_miss_sim = simulate_interception(
                target_x0=target_x0.copy(), dt=0.05, N=4.0, kill_radius=15.0
            )

            env.reset(seed=0)
            env.target_state = target_x0.copy()
            env.missile_state = initial_missile_state(target_x0)
            env.current_step = 0
            env.prev_range = compute_los(env.target_state, env.missile_state).range
            env.min_range = env.prev_range

            terminated = truncated = False
            info = {}
            while not (terminated or truncated):
                a_cmd, _ = compute_pronav_acceleration(
                    env.target_state, env.missile_state,
                    N=4.0, max_accel=env.max_accel, include_gravity=False
                )
                action = np.clip(a_cmd / env.max_accel, -1.0, 1.0)
                _, _, terminated, truncated, info = env.step(action)

            self.assertEqual(info["hit"], hit_sim)
            self.assertAlmostEqual(info["min_range"], min_miss_sim, delta=10.0)


if __name__ == '__main__':
    unittest.main()
