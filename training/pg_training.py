"""
Policy Gradient Training Script — trains PPO and A2C on CropMarket-v0
using Stable Baselines 3.

Runs 10 hyperparameter configurations per algorithm, logs results to CSV,
and saves the best models to models/pg/.

Usage:
    python training/pg_training.py              # full runs (PPO + A2C)
    python training/pg_training.py --smoke-test # quick single run each
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.evaluation import evaluate_policy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import environment  # noqa: F401, E402
import gymnasium as gym  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "pg")
TOTAL_TIMESTEPS = 100_000
EVAL_EPISODES = 10

# ---------- PPO hyperparameter configurations ----------
PPO_HYPERPARAMS = [
    # run_id, lr, n_steps, gamma, ent_coef, vf_coef, gae_lambda, clip_range, n_epochs, net_arch
    (1,  3e-4, 2048, 0.99, 0.01,  0.5, 0.95, 0.2, 10, [64, 64]),
    (2,  1e-3, 2048, 0.99, 0.01,  0.5, 0.95, 0.2, 10, [64, 64]),
    (3,  3e-4, 1024, 0.99, 0.005, 0.5, 0.95, 0.1, 10, [128, 128]),
    (4,  1e-4, 2048, 0.95, 0.02,  0.5, 0.98, 0.2,  5, [64, 64]),
    (5,  5e-4, 2048, 0.99, 0.0,   0.5, 0.95, 0.3, 10, [128, 64]),
    (6,  3e-4, 4096, 0.99, 0.01,  0.25,0.95, 0.2, 15, [256, 128]),
    (7,  3e-4, 2048, 0.98, 0.01,  0.5, 0.90, 0.2, 10, [64, 64]),
    (8,  1e-3, 1024, 0.99, 0.005, 0.5, 0.95, 0.2,  5, [128, 128]),
    (9,  5e-4, 2048, 0.95, 0.02,  0.5, 0.95, 0.15,10, [64, 32]),
    (10, 3e-4, 2048, 0.99, 0.01,  0.5, 0.95, 0.2, 10, [256, 256]),
]

# ---------- A2C hyperparameter configurations ----------
A2C_HYPERPARAMS = [
    # run_id, lr, n_steps, gamma, ent_coef, vf_coef, gae_lambda, net_arch
    (1,  7e-4,    5, 0.99, 0.01,  0.5, 1.0,  [64, 64]),
    (2,  1e-3,    5, 0.99, 0.01,  0.5, 1.0,  [64, 64]),
    (3,  7e-4,   16, 0.99, 0.005, 0.25,0.95, [128, 128]),
    (4,  1e-4,    5, 0.95, 0.02,  0.5, 1.0,  [64, 64]),
    (5,  5e-4,   10, 0.99, 0.0,   0.5, 0.95, [128, 64]),
    (6,  3e-4,   20, 0.99, 0.01,  0.5, 0.98, [256, 128]),
    (7,  7e-4,    5, 0.98, 0.01,  0.5, 0.90, [64, 64]),
    (8,  1e-3,   10, 0.99, 0.005, 0.5, 0.95, [128, 128]),
    (9,  5e-4,    5, 0.95, 0.02,  0.5, 1.0,  [64, 32]),
    (10, 7e-4,   16, 0.99, 0.01,  0.5, 1.0,  [256, 256]),
]


def train_one(algo_cls, algo_name, run_id, lr, n_steps, gamma, ent_coef,
              vf_coef, gae_lambda, net_arch, clip_range=None, n_epochs=None):
    """Train a single PPO/A2C configuration."""
    print(f"\n{'='*60}")
    print(f"{algo_name} Run {run_id}/10")
    print(f"  lr={lr}, n_steps={n_steps}, gamma={gamma}, "
          f"ent_coef={ent_coef}, vf_coef={vf_coef}, gae_lambda={gae_lambda}, "
          f"arch={net_arch}")
    if clip_range is not None:
        print(f"  clip_range={clip_range}, n_epochs={n_epochs}")
    print(f"{'='*60}")

    env = gym.make("CropMarket-v0")
    start = time.time()

    kwargs = dict(
        policy="MlpPolicy",
        env=env,
        learning_rate=lr,
        n_steps=n_steps,
        gamma=gamma,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        gae_lambda=gae_lambda,
        policy_kwargs={"net_arch": net_arch},
        verbose=0,
        seed=run_id,
    )
    if clip_range is not None:
        kwargs["clip_range"] = clip_range
        kwargs["n_epochs"] = n_epochs

    model = algo_cls(**kwargs)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    elapsed = time.time() - start

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=EVAL_EPISODES)
    print(f"  → Mean reward: {mean_reward:.2f} ± {std_reward:.2f} ({elapsed:.1f}s)")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{algo_name.lower()}_run_{run_id}")
    model.save(model_path)

    env.close()
    result = {
        "algorithm": algo_name,
        "run_id": run_id,
        "learning_rate": lr,
        "n_steps": n_steps,
        "gamma": gamma,
        "ent_coef": ent_coef,
        "vf_coef": vf_coef,
        "gae_lambda": gae_lambda,
        "net_arch": str(net_arch),
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "training_time_s": round(elapsed, 1),
    }
    if clip_range is not None:
        result["clip_range"] = clip_range
        result["n_epochs"] = n_epochs
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    all_results = []
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- PPO ---
    print("\n" + "=" * 60)
    print("TRAINING PPO")
    print("=" * 60)
    ppo_configs = PPO_HYPERPARAMS[:1] if args.smoke_test else PPO_HYPERPARAMS
    ppo_results = []
    for cfg in ppo_configs:
        run_id, lr, n_steps, gamma, ent_coef, vf_coef, gae_lambda, clip_range, n_epochs, net_arch = cfg
        res = train_one(PPO, "PPO", run_id, lr, n_steps, gamma, ent_coef,
                        vf_coef, gae_lambda, net_arch, clip_range, n_epochs)
        ppo_results.append(res)
        all_results.append(res)

    # --- A2C ---
    print("\n" + "=" * 60)
    print("TRAINING A2C")
    print("=" * 60)
    a2c_configs = A2C_HYPERPARAMS[:1] if args.smoke_test else A2C_HYPERPARAMS
    a2c_results = []
    for cfg in a2c_configs:
        run_id, lr, n_steps, gamma, ent_coef, vf_coef, gae_lambda, net_arch = cfg
        res = train_one(A2C, "A2C", run_id, lr, n_steps, gamma, ent_coef,
                        vf_coef, gae_lambda, net_arch)
        a2c_results.append(res)
        all_results.append(res)

    # save CSV
    csv_path = os.path.join(RESULTS_DIR, "pg_results.csv")
    fieldnames = list(all_results[0].keys())
    # Make sure all fieldnames are captured
    for r in all_results:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved to {csv_path}")

    # best per algorithm
    for name, results in [("PPO", ppo_results), ("A2C", a2c_results)]:
        best = max(results, key=lambda r: r["mean_reward"])
        print(f"Best {name}: Run {best['run_id']} — mean reward {best['mean_reward']:.2f}")


if __name__ == "__main__":
    main()
