import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from patriot.sim.environment import get_lti_matrices
from patriot.vv.engine import (
    check_reachability,
    check_stability,
    run_full_vv_suite,
    run_monte_carlo_validation,
)


class TestVVEngine(unittest.TestCase):

    def test_structural_lti_checks(self):
        A, B = get_lti_matrices(0.05)
        rank, reachable, _ = check_reachability(A, B)
        self.assertEqual(rank, A.shape[0])
        self.assertTrue(reachable)
        _, asymptotically_stable, marginally_stable = check_stability(A)
        self.assertTrue(marginally_stable)
        self.assertFalse(asymptotically_stable)

    def test_monte_carlo_records_fault_metrics(self):
        result = run_monte_carlo_validation(
            num_runs=2,
            verbose=False,
            delay_steps=1,
            dropout_prob=1.0,
            first_seed=7,
        )
        self.assertEqual(result["delay_steps"], 1)
        self.assertEqual(result["dropout_prob"], 1.0)
        self.assertEqual(result["first_seed"], 7)
        self.assertEqual(result["fault_injection"]["observed_held_fraction"], 1.0)
        self.assertGreaterEqual(result["fault_injection"]["max_sensor_age_steps"], 1)
        ci_low, ci_high = result["success_rate_ci95"]
        self.assertLessEqual(0.0, ci_low)
        self.assertLessEqual(ci_low, result["success_rate"])
        self.assertLessEqual(result["success_rate"], ci_high)
        self.assertLessEqual(ci_high, 100.0)
        self.assertEqual([episode["seed"] for episode in result["episodes"]], [7, 8])
        for episode in result["episodes"]:
            self.assertEqual(episode["sensor_held_fraction"], 1.0)
            self.assertIn("hit", episode)

    def test_monte_carlo_is_deterministic_for_same_seed(self):
        first = run_monte_carlo_validation(
            num_runs=1, verbose=False, delay_steps=1, dropout_prob=0.5, first_seed=11
        )
        second = run_monte_carlo_validation(
            num_runs=1, verbose=False, delay_steps=1, dropout_prob=0.5, first_seed=11
        )
        self.assertEqual(first["episodes"], second["episodes"])
        self.assertEqual(first["success_rate_ci95"], second["success_rate_ci95"])

    def test_monte_carlo_rejects_non_positive_runs(self):
        with self.assertRaises(ValueError):
            run_monte_carlo_validation(num_runs=0, verbose=False)

    def test_vv_suite_writes_summary_and_episode_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "vv_summary.json"
            with redirect_stdout(StringIO()):
                run_full_vv_suite(num_monte_carlo=1, first_seed=5, out_path=out)

            csv_path = out.with_name("vv_summary_episodes.csv")
            self.assertTrue(out.exists())
            self.assertTrue(csv_path.exists())

            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(payload["structural"]["reachable"])
            self.assertEqual(payload["num_runs"], 1)
            self.assertEqual(payload["first_seed"], 5)
            self.assertIn("fault_injection", payload)
            self.assertNotIn("episodes", payload)

            with csv_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["seed"], "5")
            self.assertIn("sensor_held_fraction", rows[0])


if __name__ == "__main__":
    unittest.main()
