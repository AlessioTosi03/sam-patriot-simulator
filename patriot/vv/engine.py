"""
engine.py - Verification & Validation Engine for SAM Patriot Simulator.

Implements formal system and control checks:
1. LTI Discrete-Time Structural Analysis (Reachability, Eigenvalues, Stability).
2. Empirical Monte Carlo Campaign (Success rate, Miss Distance statistics).
"""

import numpy as np
import time
from pathlib import Path

from patriot.sim.environment import get_lti_matrices
from patriot.rl.env import PatriotInterceptionEnv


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
) -> dict:
    """
    Runs a batch of Monte Carlo simulations with the shipped learned controller
    to statistically validate the interceptor against randomized threats.
    """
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
    env = PatriotInterceptionEnv(dt=dt, kill_radius=kill_radius)

    start_time = time.time()

    miss_distances = []
    intercepted_flags = []
    flight_times = []

    for i in range(num_runs):
        obs, _ = env.reset(seed=i)
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        miss_distances.append(float(info["min_range"]))
        intercepted_flags.append(bool(info["hit"]))
        flight_times.append(float(info["step"]) * dt)

        if verbose and (i + 1) % 10 == 0:
            print(f"  > Completed {i + 1}/{num_runs} runs...")

    env.close()
    elapsed = time.time() - start_time

    miss_arr = np.array(miss_distances)
    success_rate = (sum(intercepted_flags) / num_runs) * 100.0

    results = {
        "num_runs": num_runs,
        "model": str(model_path),
        "elapsed_seconds": elapsed,
        "success_rate": success_rate,
        "intercepted_count": sum(intercepted_flags),
        "mean_miss_distance": float(np.mean(miss_arr)),
        "std_miss_distance": float(np.std(miss_arr)),
        "min_miss_distance": float(np.min(miss_arr)),
        "max_miss_distance": float(np.max(miss_arr)),
        "mean_flight_time": float(np.mean(flight_times)),
        "miss_distances": miss_distances
    }

    return results


def run_full_vv_suite(num_monte_carlo: int = 50):
    """
    Executes the complete V&V suite and prints a formatted report
    suitable for a formal verification report.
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

    print("\n2. VALIDAZIONE STATISTICA MONTE CARLO")
    print("-" * 70)
    mc = run_monte_carlo_validation(num_runs=num_monte_carlo, verbose=True)

    print("\n" + "=" * 70)
    print("REPORT CONCLUSIVO DI VERIFICA E VALIDAZIONE (V&V)")
    print("=" * 70)
    print(f"Numero di simulazioni testate:    {mc['num_runs']}")
    print(f"Modello appreso:                  {Path(mc['model']).name}")
    print(f"Tempo di esecuzione:              {mc['elapsed_seconds']:.2f} s ({mc['elapsed_seconds']/mc['num_runs']*1000:.1f} ms/run)")
    print(f"Tasso di Successo (Intercettati):  {mc['success_rate']:.1f}% ({mc['intercepted_count']}/{mc['num_runs']})")
    print(f"Miss Distance Media:              {mc['mean_miss_distance']:.2f} m (± {mc['std_miss_distance']:.2f} m)")
    print(f"Miss Distance Minima:             {mc['min_miss_distance']:.2f} m")
    print(f"Miss Distance Massima:            {mc['max_miss_distance']:.2f} m")
    print(f"Tempo Medio di Volo:              {mc['mean_flight_time']:.2f} s")
    print("=" * 70)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Verification & Validation report for the Patriot simulator"
    )
    parser.add_argument("--monte-carlo", type=int, default=50,
                        help="Number of Monte Carlo runs (default: 50)")
    args = parser.parse_args()
    run_full_vv_suite(num_monte_carlo=args.monte_carlo)
