import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from patriot.rl.env import ENV_ID, SENSOR_DIM, PatriotInterceptionEnv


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

    def test_sensor_delay_returns_observation_from_requested_step(self):
        delayed = PatriotInterceptionEnv(delay_steps=2)
        baseline = PatriotInterceptionEnv()
        initial_obs, _ = delayed.reset(seed=23)
        baseline.reset(seed=23)
        action = np.zeros(3, dtype=np.float32)
        delayed_obs = [delayed.step(action)[0] for _ in range(3)]
        baseline_obs = [baseline.step(action)[0] for _ in range(3)]
        for obs in delayed_obs[:2]:
            np.testing.assert_array_equal(obs[:SENSOR_DIM], initial_obs[:SENSOR_DIM])
        np.testing.assert_array_equal(
            delayed_obs[2][:SENSOR_DIM], baseline_obs[0][:SENSOR_DIM]
        )
        for delayed_step_obs, baseline_step_obs in zip(delayed_obs, baseline_obs):
            # INS channels are internal and must stay current.
            np.testing.assert_array_equal(
                delayed_step_obs[SENSOR_DIM:], baseline_step_obs[SENSOR_DIM:]
            )

        initial_obs, _ = delayed.reset(seed=24)
        np.testing.assert_array_equal(
            delayed.step(action)[0][:SENSOR_DIM], initial_obs[:SENSOR_DIM]
        )

    def test_dropout_holds_last_valid_observation_and_reset_clears_state(self):
        env = PatriotInterceptionEnv(dropout_prob=1.0)
        baseline = PatriotInterceptionEnv()
        reset_obs, _ = env.reset(seed=31)
        baseline.reset(seed=31)
        action = np.zeros(3, dtype=np.float32)
        for _ in range(3):
            obs = env.step(action)[0]
            baseline_obs = baseline.step(action)[0]
            np.testing.assert_array_equal(obs[:SENSOR_DIM], reset_obs[:SENSOR_DIM])
            np.testing.assert_array_equal(obs[SENSOR_DIM:], baseline_obs[SENSOR_DIM:])
        reset_obs, _ = env.reset(seed=32)
        np.testing.assert_array_equal(
            env.step(action)[0][:SENSOR_DIM], reset_obs[:SENSOR_DIM]
        )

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


if __name__ == '__main__':
    unittest.main()
