"""
REINFORCE Training Script — vanilla policy gradient with optional baseline.

Since Stable Baselines 3 does not include a REINFORCE implementation,
this is a custom PyTorch implementation that follows a similar interface.

Runs 10 hyperparameter configurations, logs results to CSV, and saves
the best model.

Usage:
    python training/reinforce.py              # full 10-run sweep
    python training/reinforce.py --smoke-test # quick single run
"""

import argparse
import csv
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import environment  # noqa: F401, E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "pg")

TOTAL_EPISODES = 1000  # per run
EVAL_EPISODES = 10

# ---------- hyperparameter configurations ----------
HYPERPARAMS = [
    # run_id, lr, gamma, hidden_sizes, use_baseline
    (1,  1e-3, 0.99, [64, 64],    True),
    (2,  5e-4, 0.99, [64, 64],    True),
    (3,  1e-3, 0.99, [128, 128],  True),
    (4,  1e-4, 0.99, [64, 64],    False),
    (5,  5e-4, 0.95, [64, 64],    True),
    (6,  1e-3, 0.99, [128, 64],   False),
    (7,  1e-3, 0.98, [64, 64],    True),
    (8,  5e-3, 0.99, [64, 64],    True),
    (9,  1e-3, 0.95, [256, 128],  True),
    (10, 5e-4, 0.99, [128, 128],  False),
]


class PolicyNetwork(nn.Module):
    """Simple MLP policy for discrete action spaces."""

    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        logits = self.net(x)
        return Categorical(logits=logits)

    def act(self, obs):
        with torch.no_grad():
            dist = self.forward(obs)
            action = dist.sample()
        return action.item(), dist.log_prob(action)


class ValueBaseline(nn.Module):
    """Simple MLP value baseline."""

    def __init__(self, obs_dim, hidden_sizes):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def compute_returns(rewards, gamma):
    """Compute discounted returns."""
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


def train_reinforce(run_id, lr, gamma, hidden_sizes, use_baseline):
    """Train a single REINFORCE configuration."""
    print(f"\n{'='*60}")
    print(f"REINFORCE Run {run_id}/10")
    print(f"  lr={lr}, gamma={gamma}, hidden={hidden_sizes}, "
          f"baseline={use_baseline}")
    print(f"{'='*60}")

    env = gym.make("CropMarket-v0")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    device = torch.device("cpu")
    policy = PolicyNetwork(obs_dim, act_dim, hidden_sizes).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    baseline = None
    baseline_optimizer = None
    if use_baseline:
        baseline = ValueBaseline(obs_dim, hidden_sizes).to(device)
        baseline_optimizer = optim.Adam(baseline.parameters(), lr=lr)

    start = time.time()
    episode_rewards = []

    for ep in range(TOTAL_EPISODES):
        obs, _ = env.reset()
        log_probs = []
        rewards = []
        states = []

        done = False
        while not done:
            obs_t = torch.FloatTensor(obs).to(device)
            states.append(obs_t)

            dist = policy(obs_t)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            obs, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)
            done = terminated or truncated

        episode_rewards.append(sum(rewards))

        # compute returns
        returns = compute_returns(rewards, gamma)
        returns_t = torch.FloatTensor(returns).to(device)

        # normalize returns
        if len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        # policy loss
        log_probs_t = torch.stack(log_probs)

        if use_baseline and baseline is not None:
            states_t = torch.stack(states)
            values = baseline(states_t)
            advantages = returns_t - values.detach()
            policy_loss = -(log_probs_t * advantages).mean()

            # baseline loss
            value_loss = nn.functional.mse_loss(values, returns_t)
            baseline_optimizer.zero_grad()
            value_loss.backward()
            baseline_optimizer.step()
        else:
            policy_loss = -(log_probs_t * returns_t).mean()

        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()

        if (ep + 1) % 50 == 0:
            avg = np.mean(episode_rewards[-50:])
            print(f"  Episode {ep+1}/{TOTAL_EPISODES} — avg reward (50): {avg:.2f}")

    elapsed = time.time() - start

    # evaluate
    eval_rewards = []
    for _ in range(EVAL_EPISODES):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            obs_t = torch.FloatTensor(obs).to(device)
            with torch.no_grad():
                dist = policy(obs_t)
                action = dist.sample().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        eval_rewards.append(ep_reward)

    mean_reward = np.mean(eval_rewards)
    std_reward = np.std(eval_rewards)
    print(f"  → Mean reward: {mean_reward:.2f} ± {std_reward:.2f} ({elapsed:.1f}s)")

    # save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"reinforce_run_{run_id}.pt")
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_sizes": hidden_sizes,
    }, model_path)

    env.close()
    return {
        "algorithm": "REINFORCE",
        "run_id": run_id,
        "learning_rate": lr,
        "gamma": gamma,
        "hidden_sizes": str(hidden_sizes),
        "use_baseline": use_baseline,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "training_time_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    configs = HYPERPARAMS[:1] if args.smoke_test else HYPERPARAMS
    results = []

    for cfg in configs:
        res = train_reinforce(*cfg)
        results.append(res)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "reinforce_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {csv_path}")
    best = max(results, key=lambda r: r["mean_reward"])
    print(f"Best REINFORCE: Run {best['run_id']} — mean reward {best['mean_reward']:.2f}")


if __name__ == "__main__":
    main()
