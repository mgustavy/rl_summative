"""
Main entry point — loads the best trained model and runs it in the
CropMarket-v0 environment with pygame visualization.

Usage:
    python main.py                                    # auto-detect best model
    python main.py --model models/dqn/dqn_run_1       # specify SB3 model
    python main.py --model models/pg/reinforce_run_1.pt --algo reinforce
"""

import argparse
import csv
import glob
import os
import sys

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import environment  # noqa: F401, E402


def find_best_model():
    """Scan results CSVs to find the overall best model."""
    best_reward = -float("inf")
    best_info = None

    csv_files = glob.glob("results/*.csv")
    for csv_path in csv_files:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                reward = float(row["mean_reward"])
                if reward > best_reward:
                    best_reward = reward
                    best_info = row

    if best_info is None:
        print("No results found. Train models first:")
        print("  python training/dqn_training.py")
        print("  python training/pg_training.py")
        print("  python training/reinforce.py")
        sys.exit(1)

    algo = best_info["algorithm"]
    run_id = best_info["run_id"]
    print(f"Best model: {algo} run {run_id} (mean reward: {best_reward:.2f})")

    if algo == "DQN":
        return f"models/dqn/dqn_run_{run_id}", algo
    elif algo == "REINFORCE":
        return f"models/pg/reinforce_run_{run_id}.pt", algo
    else:
        return f"models/pg/{algo.lower()}_run_{run_id}", algo


def load_reinforce_model(model_path, env):
    """Load a custom REINFORCE model."""
    from training.reinforce import PolicyNetwork
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    policy = PolicyNetwork(
        checkpoint["obs_dim"],
        checkpoint["act_dim"],
        checkpoint["hidden_sizes"],
    )
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    return policy


def run_episode(env, model, algo):
    """Run one full episode with rendering."""
    obs, info = env.reset(seed=42)
    total_reward = 0.0
    done = False
    step = 0

    print("\n" + "=" * 60)
    print(f"Running best {algo} agent")
    print("=" * 60)

    while not done:
        if algo == "REINFORCE":
            obs_t = torch.FloatTensor(obs)
            with torch.no_grad():
                dist = model(obs_t)
                action = dist.sample().item()
        else:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step += 1

        print(f"Day {info['day']:3d} | "
              f"Action: {env.unwrapped.ACTION_NAMES[action]:18s} | "
              f"Reward: {reward:+7.2f} | "
              f"Total: {total_reward:+8.2f} | "
              f"Budget: {info['budget_actual']:.0f} RWF")

    print(f"\n--- Episode finished after {step} days ---")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total revenue: {info['total_revenue']:.2f}")
    return total_reward


def main():
    parser = argparse.ArgumentParser(description="Run best RL agent on CropMarket-v0")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to saved model")
    parser.add_argument("--algo", type=str, default=None,
                        choices=["DQN", "PPO", "A2C", "REINFORCE", "reinforce"],
                        help="Algorithm name (auto-detected if not specified)")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of episodes to run")
    args = parser.parse_args()

    if args.model is None:
        model_path, algo = find_best_model()
    else:
        model_path = args.model
        algo = args.algo or "DQN"

    algo = algo.upper()
    env = gym.make("CropMarket-v0", render_mode="human")

    if algo == "REINFORCE":
        model = load_reinforce_model(model_path, env)
    else:
        from stable_baselines3 import DQN, PPO, A2C
        algo_cls = {"DQN": DQN, "PPO": PPO, "A2C": A2C}[algo]
        model = algo_cls.load(model_path, env=env)

    rewards = []
    for ep in range(args.episodes):
        if args.episodes > 1:
            print(f"\n--- Episode {ep + 1}/{args.episodes} ---")
        r = run_episode(env, model, algo)
        rewards.append(r)

    if args.episodes > 1:
        print(f"\nAverage reward over {args.episodes} episodes: "
              f"{np.mean(rewards):.2f} ± {np.std(rewards):.2f}")

    env.close()


if __name__ == "__main__":
    main()
