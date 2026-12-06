"""
train_dagger.py - DAgger (Dataset Aggregation) for the Patriot interceptor.

DAgger fixes the distribution shift of plain behavior cloning:
1. Start from a BC policy trained on expert demonstrations.
2. Let the *student* fly, record the states it actually visits.
3. Ask the expert for the correct action on those states.
4. Aggregate the new labelled states and retrain the actor.
5. Repeat, keeping the best model on a fixed selection set.

The expert is a classical proportional-navigation law used only to generate
offline labels; it is not exposed as a runtime guidance mode.

Example:
    python run.py train --iterations 3 --rollout-episodes 100
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from patriot.sim.guidance import compute_los
from patriot.rl.env import ENV_ID, PatriotInterceptionEnv


def expert_action(env: PatriotInterceptionEnv) -> np.ndarray:
    """Normalized proportional-navigation command for the current state.

    This is the offline teacher used to label demonstrations; it is not a
    runtime policy of the project.
    """
    los = compute_los(env.target_state, env.missile_state)
    if los.v_closing > 0.0 and los.range > 1.0:
        a_cmd = 4.0 * los.v_closing * np.cross(los.omega_los, los.u_r)
    else:
        a_cmd = np.zeros(3)

    accel_mag = float(np.linalg.norm(a_cmd))
    if accel_mag > env.max_accel:
        a_cmd *= env.max_accel / accel_mag
    return np.clip(a_cmd / env.max_accel, -1.0, 1.0).astype(np.float32)


def collect_expert(n_episodes: int, seed: int, gamma: float = 0.999):
    """Collect expert demonstrations and Monte-Carlo returns-to-go."""
    env = PatriotInterceptionEnv()
    observations, actions, returns = [], [], []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        ep_obs, ep_act, ep_rew = [], [], []
        done = False
        while not done:
            action = expert_action(env)
            ep_obs.append(obs)
            ep_act.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_rew.append(float(reward))
            done = terminated or truncated

        ep_ret = []
        g = 0.0
        for r in reversed(ep_rew):
            g = r + gamma * g
            ep_ret.append(g)
        ep_ret.reverse()

        observations.extend(ep_obs)
        actions.extend(ep_act)
        returns.extend(ep_ret)

    return (np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            np.asarray(returns, dtype=np.float32))


def evaluate_hit_rate(model, episodes: int, seed: int) -> float:
    """Deterministic hit rate over a fixed set of scenarios."""
    env = gym.make(ENV_ID)
    hits = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        hits.append(bool(info["hit"]))
    env.close()
    return float(np.mean(hits))


def train_actor(model, obs, act, epochs: int, batch: int, lr: float) -> float:
    """Supervised update of the Gaussian policy mean (behavior cloning)."""
    policy = model.policy
    params = (list(policy.mlp_extractor.policy_net.parameters())
              + list(policy.action_net.parameters()))
    optimizer = torch.optim.Adam(params, lr=lr)

    obs_t = torch.as_tensor(obs, device=policy.device)
    act_t = torch.as_tensor(act, device=policy.device)

    total_loss = 0.0
    for _ in range(epochs):
        permutation = torch.randperm(len(obs_t), device=policy.device)
        total_loss = 0.0
        for i in range(0, len(obs_t), batch):
            idx = permutation[i:i + batch]
            features = policy.extract_features(obs_t[idx])
            latent_pi, _ = policy.mlp_extractor(features)
            predicted = policy.action_net(latent_pi)
            loss = F.mse_loss(predicted, act_t[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
    return total_loss / len(obs_t)


def rollout_student(model, env, episodes: int, seed: int, noise: float):
    """Run the student policy and label the visited states with the expert."""
    observations, expert_actions = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        while not done:
            student_action, _ = model.predict(obs, deterministic=True)
            if noise > 0.0:
                student_action = np.clip(
                    student_action + np.random.normal(0.0, noise, size=3), -1.0, 1.0
                )

            # DAgger label: what the expert would do in the state the student sees
            observations.append(obs)
            expert_actions.append(expert_action(env))

            obs, _, terminated, truncated, _ = env.step(student_action)
            done = terminated or truncated

    return (np.asarray(observations, dtype=np.float32),
            np.asarray(expert_actions, dtype=np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description="DAgger for PatriotInterception-v0")
    parser.add_argument("--bc-episodes", type=int, default=300)
    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--rollout-episodes", type=int, default=100)
    parser.add_argument("--epochs-per-iter", type=int, default=10)
    parser.add_argument("--selection-episodes", type=int, default=100)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--noise", type=float, default=0.05,
                        help="Exploration noise on the student actions during rollouts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, default="models/dagger_patriot")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_path = output.with_name(output.name + "_best")

    # The Stable-Baselines3 policy class is used as a container for the policy
    # network (same architecture as the BC model), so the two models are
    # directly comparable.
    training_env = DummyVecEnv([lambda: gym.make(ENV_ID)])
    model = PPO(
        "MlpPolicy",
        training_env,
        n_steps=256,
        batch_size=64,
        policy_kwargs=dict(net_arch=[128, 128], log_std_init=-2.0),
        verbose=0,
        seed=args.seed,
        device=args.device,
    )

    print(f"Collecting {args.bc_episodes} expert demonstrations...")
    obs, act, _ = collect_expert(args.bc_episodes, seed=args.seed)
    print(f"Expert dataset: {len(obs)} transitions")

    print("Initial behavior cloning...")
    start = time.time()
    mse = train_actor(model, obs, act, args.bc_epochs, args.batch, lr=1e-3)
    print(f"  BC done in {time.time() - start:.1f} s, MSE = {mse:.6f}")

    selection_seed = 30_000
    bc_hit = evaluate_hit_rate(model, args.selection_episodes, selection_seed)
    print(f"BC hit rate (selection, {args.selection_episodes} scenarios): "
          f"{100.0 * bc_hit:.1f}%")

    model.save(str(output.with_name(output.name + "_bc")))
    best_hit = bc_hit
    model.save(str(best_path))

    history = [{"iteration": 0, "stage": "bc", "dataset": int(len(obs)),
                "hit_rate": bc_hit, "mse": mse}]

    env = PatriotInterceptionEnv()

    for iteration in range(1, args.iterations + 1):
        print(f"\nDAgger iteration {iteration}/{args.iterations}")
        start = time.time()
        new_obs, new_act = rollout_student(
            model, env, args.rollout_episodes,
            seed=40_000 + 1_000 * iteration,
            noise=args.noise,
        )
        obs = np.concatenate([obs, new_obs])
        act = np.concatenate([act, new_act])
        print(f"  collected {len(new_obs)} student states "
              f"(dataset now {len(obs)} transitions) in {time.time() - start:.1f} s")

        start = time.time()
        mse = train_actor(model, obs, act, args.epochs_per_iter, args.batch, lr=3e-4)
        print(f"  retrained in {time.time() - start:.1f} s, MSE = {mse:.6f}")

        hit = evaluate_hit_rate(model, args.selection_episodes, selection_seed)
        print(f"  hit rate (selection): {100.0 * hit:.1f}%")

        history.append({"iteration": iteration, "stage": "dagger",
                        "dataset": int(len(obs)), "hit_rate": hit, "mse": mse})

        if hit > best_hit:
            best_hit = hit
            model.save(str(best_path))
            print("  new best model saved")

    # Ship the best checkpoint, not necessarily the last one
    best_model = PPO.load(str(best_path), device=args.device)
    best_model.save(str(output))
    print(f"\nFinal model (best DAgger checkpoint) saved to {output}.zip")
    print(f"Best selection hit rate: {100.0 * best_hit:.1f}% "
          f"(BC was {100.0 * bc_hit:.1f}%)")

    summary = {
        "bc_episodes": args.bc_episodes,
        "bc_hit_rate": bc_hit,
        "iterations": args.iterations,
        "rollout_episodes": args.rollout_episodes,
        "best_hit_rate": best_hit,
        "history": history,
    }
    summary_path = output.with_name(output.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary saved to {summary_path}")

    env.close()
    training_env.close()


if __name__ == "__main__":
    main()
