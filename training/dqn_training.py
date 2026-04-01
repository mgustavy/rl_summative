"""
DQN Training Script — trains DQN on CropMarket-v0 using Stable Baselines 3.

Runs 10 hyperparameter configurations, logs results to CSV, and saves the
best model to models/dqn/.

Usage:
    python training/dqn_training.py              # full 10-run sweep
    python training/dqn_training.py --smoke-test # quick single run
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

# add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import environment  # noqa: F401, E402
import gymnasium as gym  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "dqn")

# ---------- hyperparameter configurations ----------
HYPERPARAMS = [
    # run_id, learning_rate, buffer_size, batch_size, gamma, exploration_fraction, target_update_interval, net_arch
    (1,  1e-3,  50000, 64,  0.99, 0.3,  500,  [64, 64]),
    (2,  5e-4,  50000, 64,  0.99, 0.2,  500,  [64, 64]),
    (3,  1e-3, 100000, 128, 0.99, 0.3, 1000,  [128, 128]),
    (4,  1e-4,  50000, 32,  0.95, 0.4,  500,  [64, 64]),
    (5,  5e-4, 100000, 64,  0.99, 0.1,  500,  [128, 64]),
    (6,  1e-3,  50000, 128, 0.98, 0.3, 1000,  [256, 128]),
    (7,  5e-4,  30000, 64,  0.99, 0.5,  250,  [64, 64]),
    (8,  1e-4, 100000, 128, 0.99, 0.2, 1000,  [128, 128]),
    (9,  5e-3,  50000, 64,  0.95, 0.3,  500,  [64, 32]),
    (10, 1e-3, 100000, 256, 0.99, 0.15, 500,  [256, 256]),
]

TOTAL_TIMESTEPS = 50_000  # per run (increase for better results)
EVAL_EPISODES = 10


def train_one(run_id, lr, buffer_size, batch_size, gamma,
              exploration_fraction, target_update_interval, net_arch):
    """Train a single DQN configuration and return results dict."""
    print(f"\n{'='*60}")
    print(f"DQN Run {run_id}/10")
    print(f"  lr={lr}, buffer={buffer_size}, batch={batch_size}, "
          f"gamma={gamma}, explore_frac={exploration_fraction}, "
          f"target_update={target_update_interval}, arch={net_arch}")
    print(f"{'='*60}")

    env = gym.make("CropMarket-v0")
    start = time.time()

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=lr,
        buffer_size=buffer_size,
        batch_size=batch_size,
        gamma=gamma,
        exploration_fraction=exploration_fraction,
        target_update_interval=target_update_interval,
        policy_kwargs={"net_arch": net_arch},
        verbose=0,
        seed=run_id,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    elapsed = time.time() - start

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=EVAL_EPISODES)
    print(f"  → Mean reward: {mean_reward:.2f} ± {std_reward:.2f} ({elapsed:.1f}s)")

    # save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"dqn_run_{run_id}")
    model.save(model_path)

    env.close()
    return {
        "algorithm": "DQN",
        "run_id": run_id,
        "learning_rate": lr,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "gamma": gamma,
        "exploration_fraction": exploration_fraction,
        "target_update_interval": target_update_interval,
        "net_arch": str(net_arch),
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "training_time_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a single quick config for testing")
    args = parser.parse_args()

    configs = HYPERPARAMS[:1] if args.smoke_test else HYPERPARAMS
    results = []

    for cfg in configs:
        res = train_one(*cfg)
        results.append(res)

    # save results to CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "dqn_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'='*60}")
    print(f"Results saved to {csv_path}")

    # identify best
    best = max(results, key=lambda r: r["mean_reward"])
    print(f"Best DQN: Run {best['run_id']} — mean reward {best['mean_reward']:.2f}")
    print(f"Best model saved at: models/dqn/dqn_run_{best['run_id']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
