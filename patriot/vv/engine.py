"""
engine.py - Verification & Validation Engine for SAM Patriot Simulator.

Implements formal system and control checks:
1. LTI Discrete-Time Structural Analysis (Reachability, Eigenvalues, Stability).
2. Empirical Monte Carlo Campaign (Success rate, Miss Distance statistics).
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from patriot.sim.environment import get_lti_matrices
from patriot.rl.env import PatriotInterceptionEnv
from patriot.rl.evaluate_rl import wilson_interval


def check_reachability(A: np.ndarray, B: np.ndarray) -> tuple[int, bool, np.ndarray]:
    """
    Computes the Reachability Matrix R = [B, AB, A^2*B, ..., A^(n-1)*B]
    and checks if the system is completely reachable (rank(R) == n).
    """
    n = A.shape[0]
    blocks = [B]
    A_pow = A.copy()

    for _ in range(1, n):
        blocks.append(A_pow @ B)
        A_pow = A_pow @ A

    R = np.hstack(blocks)
    rank = int(np.linalg.matrix_rank(R))
    is_reachable = (rank == n)
    return rank, is_reachable, R


def check_stability(A: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    """
    Computes discrete-time eigenvalues lambda_i of state matrix A.
    - Strictly Asymptotically Stable if |lambda_i| < 1 for all i.
    - Marginally Stable (Lyapunov) if |lambda_i| <= 1.
    """
    eigvals = np.linalg.eigvals(A)
    magnitudes = np.abs(eigvals)

    is_asymptotically_stable = bool(np.all(magnitudes < 1.0 - 1e-6))
    is_marginally_stable = bool(np.all(magnitudes <= 1.0 + 1e-6))

    return eigvals, is_asymptotically_stable, is_marginally_stable


def run_monte_carlo_validation(
    num_runs: int = 50,
    kill_radius: float = 15.0,
    dt: float = 0.05,
    verbose: bool = True,
    model_path: str | Path | None = None,
    delay_steps: int = 0,
    dropout_prob: float = 0.0,
    first_seed: int = 0,
) -> dict:
    """
    Runs a batch of Monte Carlo simulations with the shipped learned controller
    to statistically validate the interceptor against randomized threats.

    Sensor-fault parameters are forwarded to the environment; per-episode and
    aggregated fault metrics (sensor age, held samples) are recorded alongside
    the engagement metrics.
    """
    if num_runs < 1:
        raise ValueError("num_runs must be a positive integer.")

    from stable_baselines3 import PPO

    if model_path is None:
        model_path = Path(__file__).resolve().parents[2] / "models" / "dagger_patriot.zip"
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Learned model not found: {model_path}. Run `python run.py train` first."
        )

    if verbose:
        print(f"\n[V&V] Running Monte Carlo Campaign ({num_runs} simulations)...")
        print(f"  > Policy: learned controller ({model_path.name})")

    model = PPO.load(str(model_path), device="cpu")
    env = PatriotInterceptionEnv(
        dt=dt,
        kill_radius=kill_radius,
        delay_steps=delay_steps,
        dropout_prob=dropout_prob,
    )

    start_time = time.time()
    episodes = []

    for i in range(num_runs):
        seed = first_seed + i
        obs, _ = env.reset(seed=seed)
        done = False
        info = {}
        steps = 0
        held = 0
        age_sum = 0
        max_age = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            age = int(info["sensor_age_steps"])
            age_sum += age
            max_age = max(max_age, age)
            held += int(bool(info["sensor_held"]))

        episodes.append({
            "seed": seed,
            "hit": bool(info["hit"]),
            "min_range": float(info["min_range"]),
            "miss_distance": float(info["miss_distance"]),
            "steps": int(info["step"]),
            "flight_time": float(info["step"]) * dt,
            "termination_reason": info.get("termination_reason"),
            "sensor_held_steps": held,
            "sensor_held_fraction": held / steps if steps else 0.0,
            "mean_sensor_age_steps": age_sum / steps if steps else 0.0,
            "max_sensor_age_steps": max_age,
        })

        if verbose and (i + 1) % 10 == 0:
            print(f"  > Completed {i + 1}/{num_runs} runs...")

    env.close()
    elapsed = time.time() - start_time

    ranges = np.array([ep["min_range"] for ep in episodes])
    intercepted_count = int(sum(ep["hit"] for ep in episodes))
    success_rate = (intercepted_count / num_runs) * 100.0
    ci_low, ci_high = wilson_interval(intercepted_count, num_runs)
    total_steps = sum(ep["steps"] for ep in episodes)
    held_steps = sum(ep["sensor_held_steps"] for ep in episodes)
    age_sum = sum(ep["mean_sensor_age_steps"] * ep["steps"] for ep in episodes)
    max_age = max(ep["max_sensor_age_steps"] for ep in episodes)

    results = {
        "num_runs": int(num_runs),
        "first_seed": int(first_seed),
        "dt": float(dt),
        "kill_radius": float(kill_radius),
        "delay_steps": env.delay_steps,
        "dropout_prob": env.dropout_prob,
        "model": str(model_path),
        "elapsed_seconds": elapsed,
        "success_rate": success_rate,
        "success_rate_ci95": [float(ci_low) * 100.0, float(ci_high) * 100.0],
        "intercepted_count": intercepted_count,
        "mean_miss_distance": float(ranges.mean()),
        "std_miss_distance": float(ranges.std()),
        "min_miss_distance": float(ranges.min()),
        "max_miss_distance": float(ranges.max()),
        "mean_flight_time": float(np.mean([ep["flight_time"] for ep in episodes])),
        "miss_distances": [float(value) for value in ranges],
        "fault_injection": {
            "delay_steps": env.delay_steps,
            "dropout_prob": env.dropout_prob,
            "total_steps": total_steps,
            "observed_held_steps": held_steps,
            "observed_held_fraction": held_steps / total_steps if total_steps else 0.0,
            "mean_sensor_age_steps": age_sum / total_steps if total_steps else 0.0,
            "max_sensor_age_steps": max_age,
        },
        "episodes": episodes,
    }

    return results


def write_vv_results(results: dict, out_path: str | Path) -> tuple[Path, Path]:
    """Write the summary JSON and the per-episode CSV; returns their paths."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_path.with_name(f"{out_path.stem}_episodes.csv")

    payload = {key: value for key, value in results.items() if key != "episodes"}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "seed", "hit", "min_range", "miss_distance", "steps", "flight_time",
        "termination_reason", "sensor_held_steps", "sensor_held_fraction",
        "mean_sensor_age_steps", "max_sensor_age_steps",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for episode in results.get("episodes", []):
            writer.writerow({key: episode.get(key) for key in fieldnames})

    return out_path, csv_path


def run_full_vv_suite(
    num_monte_carlo: int = 50,
    delay_steps: int = 0,
    dropout_prob: float = 0.0,
    first_seed: int = 0,
    out_path: str | Path | None = None,
):
    """
    Executes the complete V&V suite and prints a formatted report
    suitable for a formal verification report. Optionally persists the
    summary JSON and per-episode CSV.
    """
    print("=" * 70)
    print("VERIFICA E VALIDAZIONE DEI SISTEMI INTELLIGENTI - PATRIOT SAM ENGINE")
    print("=" * 70)

    dt = 0.05
    A, B = get_lti_matrices(dt)

    print("\n1. ANALISI STRUTTURALE LTI (TEMPO DISCRETO)")
    print("-" * 70)
    print(f"Dimensioni dello spazio di stato: n = {A.shape[0]} (Posizione 3D + Velocità 3D)")
    print(f"Dimensioni degli ingressi:         m = {B.shape[1]} (Accelerazione di controllo 3D)")

    rank_R, is_reachable, _ = check_reachability(A, B)
    print(f"\nRaggiungibilità (Controllabilità):")
    print(f"  - Rango Matrice di Raggiungibilità R: {rank_R} / {A.shape[0]}")
    print(f"  - Esito: {'COMPLETAMENTE RAGGIUNGIBILE (Full Rank)' if is_reachable else 'NON RAGGIUNGIBILE'}")

    eigvals, is_asymp, is_marg = check_stability(A)
    print(f"\nStabilità a Ciclo Aperto (Autovalori di A):")
    print(f"  - Autovalori: {np.round(eigvals, 4)}")
    print(f"  - Modulo |lambda_i|: {np.round(np.abs(eigvals), 4)}")
    if is_asymp:
        stab_str = "Asintoticamente Stabile (|lambda| < 1)"
    elif is_marg:
        stab_str = "Marginalmente Stabile (|lambda| = 1, tipico del moto inerziale puro)"
    else:
        stab_str = "Instabile (|lambda| > 1)"
    print(f"  - Esito: {stab_str}")

    structural = {
        "state_dim": int(A.shape[0]),
        "input_dim": int(B.shape[1]),
        "reachability_rank": int(rank_R),
        "reachable": bool(is_reachable),
        "eigenvalue_magnitudes": [float(abs(value)) for value in eigvals],
        "asymptotically_stable": bool(is_asymp),
        "marginally_stable": bool(is_marg),
    }

    print("\n2. VALIDAZIONE STATISTICA MONTE CARLO")
    print("-" * 70)
    mc = run_monte_carlo_validation(
        num_runs=num_monte_carlo,
        verbose=True,
        delay_steps=delay_steps,
        dropout_prob=dropout_prob,
        first_seed=first_seed,
    )
    faults = mc["fault_injection"]

    print("\n" + "=" * 70)
    print("REPORT CONCLUSIVO DI VERIFICA E VALIDAZIONE (V&V)")
    print("=" * 70)
    print(f"Numero di simulazioni testate:    {mc['num_runs']}")
    print(f"Modello appreso:                  {Path(mc['model']).name}")
    print(f"Tempo di esecuzione:              {mc['elapsed_seconds']:.2f} s ({mc['elapsed_seconds']/mc['num_runs']*1000:.1f} ms/run)")
    ci_low, ci_high = mc["success_rate_ci95"]
    print(f"Tasso di Successo (Intercettati):  {mc['success_rate']:.1f}% ({mc['intercepted_count']}/{mc['num_runs']})  95% CI [{ci_low:.1f}, {ci_high:.1f}]%")
    print(f"Miss Distance Media:              {mc['mean_miss_distance']:.2f} m (± {mc['std_miss_distance']:.2f} m)")
    print(f"Miss Distance Minima:             {mc['min_miss_distance']:.2f} m")
    print(f"Miss Distance Massima:            {mc['max_miss_distance']:.2f} m")
    print(f"Tempo Medio di Volo:              {mc['mean_flight_time']:.2f} s")
    print(f"Delay configurato:                 {mc['delay_steps']} step ({mc['delay_steps'] * mc['dt']:.2f} s)")
    print(f"Dropout configurato:               {mc['dropout_prob']:.3f}")
    print(f"Frazione osservazioni held:        {faults['observed_held_fraction']:.3%} ({faults['observed_held_steps']}/{faults['total_steps']})")
    print(f"Età media osservazione:            {faults['mean_sensor_age_steps']:.2f} step")
    print(f"Età massima osservazione:          {faults['max_sensor_age_steps']} step")
    print("=" * 70)

    summary = dict(mc)
    summary["structural"] = structural
    if out_path is not None:
        json_path, csv_path = write_vv_results(summary, out_path)
        print(f"\nRisultati salvati in: {json_path} e {csv_path}")
    return summary


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Verification & Validation report for the Patriot simulator"
    )
    parser.add_argument("--monte-carlo", type=int, default=50,
                        help="Number of Monte Carlo runs (default: 50)")
    parser.add_argument("--delay-steps", type=int, default=0,
                        help="Observation delay in steps (default: 0)")
    parser.add_argument("--dropout-prob", type=float, default=0.0,
                        help="Observation dropout probability in [0, 1] (default: 0.0)")
    parser.add_argument("--first-seed", type=int, default=0,
                        help="First Monte Carlo seed (default: 0)")
    parser.add_argument("--out", type=str, default="results/vv_summary.json",
                        help="Summary JSON path (default: results/vv_summary.json)")
    args = parser.parse_args()
    run_full_vv_suite(
        num_monte_carlo=args.monte_carlo,
        delay_steps=args.delay_steps,
        dropout_prob=args.dropout_prob,
        first_seed=args.first_seed,
        out_path=args.out,
    )
