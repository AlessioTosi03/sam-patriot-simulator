"""3D demo of the shipped learned guidance controller."""

from pathlib import Path

import numpy as np

from patriot.rl.env import PatriotInterceptionEnv
from .visualization import animate_trajectory

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "dagger_patriot.zip"


def load_model(path: Path = MODEL_PATH):
    from stable_baselines3 import PPO
    return PPO.load(str(path), device="cpu")


def run_episode(model, seed=None) -> dict:
    """Fly one engagement with the learned policy and record the trajectories."""
    env = PatriotInterceptionEnv()
    obs, reset_info = env.reset(seed=seed)

    missile_traj = [env.missile_state.copy()]
    target_traj = [env.target_state.copy()]
    total_reward = 0.0
    terminated = truncated = False
    info = {}

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        missile_traj.append(env.missile_state.copy())
        target_traj.append(env.target_state.copy())

    env.close()
    return {
        "missile": np.array(missile_traj),
        "target": np.array(target_traj),
        "info": info,
        "return": total_reward,
        "initial_range": reset_info["initial_range"],
    }


def _title(result: dict) -> str:
    info = result["info"]
    outcome = "hit" if info["hit"] else "miss"
    return (f"Patriot SAM: learned guidance "
            f"({outcome}, min range {info['min_range']:.1f} m)")


def run() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Learned model not found: {MODEL_PATH}. Run `python run.py train` first."
        )

    model = load_model()
    result = run_episode(model)
    info = result["info"]
    missile_x0 = result["missile"][0]
    target_x0 = result["target"][0]

    print("=" * 70)
    print("PATRIOT SAM SIMULATOR - LEARNED GUIDANCE DEMO")
    print("=" * 70)
    print(f"Target Initial State:  Pos [{target_x0[0]:.1f}, {target_x0[1]:.1f}, {target_x0[2]:.1f}] m")
    print(f"                       Vel [{target_x0[3]:.1f}, {target_x0[4]:.1f}, {target_x0[5]:.1f}] m/s")
    print(f"Missile Initial State: Pos [{missile_x0[0]:.1f}, {missile_x0[1]:.1f}, {missile_x0[2]:.1f}] m")
    print(f"                       Vel [{missile_x0[3]:.1f}, {missile_x0[4]:.1f}, {missile_x0[5]:.1f}] m/s")
    print("-" * 70)
    print(f"Simulation completed in {info['step']} steps ({info['step'] * 0.05:.2f} s)")
    print(f"Initial Range (R_0):          {result['initial_range']:.2f} m")
    print(f"Minimum Miss Distance:        {info['min_range']:.2f} m")
    print(f"Target Intercepted:           {'YES' if info['hit'] else 'NO'}")
    print(f"Termination Reason:           {info['termination_reason']}")
    print(f"Episode Return:               {result['return']:.2f}")
    print("=" * 70)

    def replay():
        new_result = run_episode(model)
        return new_result["missile"], new_result["target"], _title(new_result)

    animate_trajectory(
        result["missile"],
        target_trajectory=result["target"],
        interval=50,
        title=_title(result),
        replay_fn=replay,
    )


if __name__ == '__main__':
    run()
