import unittest
from pathlib import Path

from stable_baselines3 import PPO

from patriot.rl.env import PatriotInterceptionEnv

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "dagger_patriot.zip"


class TestShippedModel(unittest.TestCase):

    def test_learned_policy_intercepts(self):
        """The shipped BC + DAgger model must fly the reference scenario to a hit."""
        self.assertTrue(MODEL_PATH.exists(), f"missing model: {MODEL_PATH}")

        model = PPO.load(str(MODEL_PATH), device="cpu")
        env = PatriotInterceptionEnv()
        obs, _ = env.reset(seed=0)

        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        kill_radius = env.kill_radius
        env.close()
        self.assertTrue(info["hit"])
        self.assertLessEqual(info["min_range"], kill_radius)


if __name__ == '__main__':
    unittest.main()
