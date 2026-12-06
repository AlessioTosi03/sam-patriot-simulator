"""
evaluate_rl.py - Paired evaluation: Random vs Classical ProNav vs learned policy.

All policies are evaluated on exactly the same scenarios (same reset seeds),
so the comparison is fair and suitable for the V&V report.

Example:
    python run.py eval --model models/bc_patriot.zip --episodes 200
"""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from patriot.sim.guidance import compute_pronav_acceleration
from patriot.rl.env import ENV_ID


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """95% confidence interval for a binomial proportion (Wilson score)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def run_episode(env, action_fn, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    terminated = truncated = False
    info = {}

    while not (terminated or truncated):
        action = action_fn(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

    return {
        "seed": seed,
        "hit": bool(info["hit"]),
        "min_range": float(info["min_range"]),
        "return": float(total_reward),
        "steps": int(info["step"]),
        "reason": info.get("termination_reason", "unknown"),
    }


def make_random_policy():
    def _policy(env, obs):
        return env.action_space.sample()
    return _policy


def make_pronav_policy(N: float = 4.0):
    def _policy(env, obs):
        unwrapped = env.unwrapped
        a_cmd, _ = compute_pronav_acceleration(
            unwrapped.target_state,
            unwrapped.missile_state,
            N=N,
            max_accel=unwrapped.max_accel,
            include_gravity=False,  # the env adds gravity trim
        )
        return np.clip(a_cmd / unwrapped.max_accel, -1.0, 1.0)
    return _policy


def make_rl_policy(model):
    def _policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action
    return _policy


def summarize(rows, label: str) -> dict:
    hits = np.array([r["hit"] for r in rows], dtype=bool)
    ranges = np.array([r["min_range"] for r in rows], dtype=float)
    returns = np.array([r["return"] for r in rows], dtype=float)
    steps = np.array([r["steps"] for r in rows], dtype=float)

    n = len(rows)
    k = int(hits.sum())
    ci_low, ci_high = wilson_interval(k, n)
    hit_ranges = ranges[hits] if k else np.array([np.nan])
    reasons = {reason: sum(1 for r in rows if r["reason"] == reason)
               for reason in ("hit", "missile_ground", "target_ground", "timeout")}

    summary = {
        "policy": label,
        "episodes": n,
        "hits": k,
        "hit_rate": k / n if n else 0.0,
        "hit_rate_ci95": [float(ci_low), float(ci_high)],
        "median_min_range_all": float(np.median(ranges)),
        "median_min_range_hits": float(np.median(hit_ranges)),
        "p95_min_range_all": float(np.percentile(ranges, 95)),
        "max_min_range": float(np.max(ranges)),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
        "termination_reasons": reasons,
    }

    print(f"\n[{label}]")
    print(f"  Hit rate            : {100.0 * summary['hit_rate']:.1f}% "
          f"({k}/{n})  95% CI [{100 * ci_low:.1f}, {100 * ci_high:.1f}]%")
    print(f"  Min range (mediana) : {summary['median_min_range_all']:.2f} m "
          f"(solo hit: {summary['median_min_range_hits']:.2f} m)")
    print(f"  Min range p95 / max : {summary['p95_min_range_all']:.1f} m / "
          f"{summary['max_min_range']:.1f} m")
    print(f"  Return medio        : {summary['mean_return']:.1f}")
    print(f"  Passi medi          : {summary['mean_steps']:.1f} "
          f"({summary['mean_steps'] * 0.05:.1f} s)")
    print(f"  Terminazioni        : {reasons}")
    return summary


def paired_table(results, name_a: str, name_b: str) -> dict:
    a = np.array([r["hit"] for r in results[name_a]], dtype=bool)
    b = np.array([r["hit"] for r in results[name_b]], dtype=bool)
    table = {
        "both_hit": int(np.sum(a & b)),
        f"only_{name_a}": int(np.sum(a & ~b)),
        f"only_{name_b}": int(np.sum(~a & b)),
        "neither": int(np.sum(~a & ~b)),
    }
    print(f"\nConfronto appaiato {name_a} vs {name_b}:")
    print(f"  entrambi colpiscono : {table['both_hit']}")
    print(f"  solo {name_a:<7}      : {table[f'only_{name_a}']}")
    print(f"  solo {name_b:<7}      : {table[f'only_{name_b}']}")
    print(f"  nessuno             : {table['neither']}")
    return table


def save_csv(results, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "seed", "hit", "min_range", "return", "steps", "reason"])
        for label, rows in results.items():
            for row in rows:
                writer.writerow([label, row["seed"], row["hit"],
                                 f"{row['min_range']:.4f}", f"{row['return']:.4f}",
                                 row["steps"], row["reason"]])
    print(f"\nDati per episodio salvati in {path}")


def save_plot(summaries, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib non disponibile: salto il grafico")
        return

    labels = [s["policy"] for s in summaries]
    rates = [100.0 * s["hit_rate"] for s in summaries]
    errors = [
        [100.0 * (s["hit_rate"] - s["hit_rate_ci95"][0]) for s in summaries],
        [100.0 * (s["hit_rate_ci95"][1] - s["hit_rate"]) for s in summaries],
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, rates, yerr=errors, capsize=6,
                  color=["#b0b0b0", "#1f77b4", "#d62728"])
    ax.set_ylabel("Hit rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Patriot interception: classical vs learned guidance")
    ax.grid(axis="y", alpha=0.3)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 2,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Grafico salvato in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Random / ProNav / learned policy on identical scenarios")
    parser.add_argument("--model", type=str, default="models/dagger_patriot.zip")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10_000,
                        help="First reset seed (scenarios are shared by all policies)")
    parser.add_argument("--out", type=str, default="results/eval_rl.csv")
    parser.add_argument("--plot", type=str, default="results/eval_rl.png")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--json", type=str, default="results/eval_rl_summary.json")
    args = parser.parse_args()

    from stable_baselines3 import PPO
    model = PPO.load(args.model, device="cpu")

    env = gym.make(ENV_ID)
    policies = {
        "random": make_random_policy(),
        "pronav": make_pronav_policy(),
        "learned": make_rl_policy(model),
    }

    seeds = [args.seed + i for i in range(args.episodes)]
    results = {}

    print(f"Valutazione su {args.episodes} scenari identici (seed {args.seed}..{seeds[-1]})")
    for label, policy in policies.items():
        if label == "random":
            # make the random baseline reproducible as well
            env.action_space.seed(args.seed)
        results[label] = [run_episode(env, policy, s) for s in seeds]

    summaries = [summarize(results[label], label) for label in policies]
    comparison = paired_table(results, "learned", "pronav")

    save_csv(results, Path(args.out))
    if not args.no_plot:
        save_plot(summaries, Path(args.plot))

    payload = {
        "scenarios": args.episodes,
        "first_seed": args.seed,
        "model": args.model,
        "summaries": summaries,
        "paired_learned_vs_pronav": comparison,
    }
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Riepilogo JSON salvato in {json_path}")

    env.close()


if __name__ == "__main__":
    main()
