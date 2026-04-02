"""
Generate all plots required for the RL Summative report.

This script:
1. Retrains the best config of each algorithm with episode reward logging
2. Generates cumulative reward plots (subplots for all methods)
3. Generates convergence/stability plots
4. Tests generalization on unseen initial states
5. Saves all plots to the report/ directory

Usage:
    python report/generate_plots.py
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import environment  # noqa: F401, E402
import gymnasium as gym  # noqa: E402

from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback

PLOT_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(PLOT_DIR, exist_ok=True)

# styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

COLORS = {"DQN": "#e63946", "PPO": "#457b9d", "A2C": "#2a9d8f", "REINFORCE": "#e9c46a"}


# ---------------------------------------------------------------
# Callback to log episode rewards during SB3 training
# ---------------------------------------------------------------
class RewardLoggerCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self._current_reward = 0.0

    def _on_step(self):
        # accumulate reward
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])
        if len(rewards) > 0:
            self._current_reward += rewards[0]
            if dones[0]:
                self.episode_rewards.append(self._current_reward)
                self._current_reward = 0.0
        return True


# ---------------------------------------------------------------
# Best configs (from results CSVs)
# ---------------------------------------------------------------
BEST_CONFIGS = {
    "DQN": dict(
        learning_rate=1e-3, buffer_size=50000, batch_size=128,
        gamma=0.98, exploration_fraction=0.3, target_update_interval=1000,
        policy_kwargs={"net_arch": [256, 128]},
    ),
    "PPO": dict(
        learning_rate=5e-4, n_steps=2048, gamma=0.95,
        ent_coef=0.02, vf_coef=0.5, gae_lambda=0.95,
        clip_range=0.15, n_epochs=10,
        policy_kwargs={"net_arch": [64, 32]},
    ),
    "A2C": dict(
        learning_rate=1e-3, n_steps=10, gamma=0.99,
        ent_coef=0.005, vf_coef=0.5, gae_lambda=0.95,
        policy_kwargs={"net_arch": [128, 128]},
    ),
}

TIMESTEPS = 100_000


def train_with_logging(algo_name, algo_cls, config):
    """Train one algorithm and return episode rewards."""
    print(f"Training {algo_name} for plots...")
    env = gym.make("CropMarket-v0")
    callback = RewardLoggerCallback()
    model = algo_cls("MlpPolicy", env, verbose=0, seed=42, **config)
    model.learn(total_timesteps=TIMESTEPS, callback=callback)
    env.close()
    print(f"  {algo_name}: {len(callback.episode_rewards)} episodes recorded")
    return callback.episode_rewards


def train_reinforce_with_logging():
    """Train REINFORCE and return episode rewards."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical

    print("Training REINFORCE for plots...")

    env = gym.make("CropMarket-v0")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # best config: run 1
    lr = 1e-3
    gamma = 0.99
    hidden_sizes = [64, 64]

    # build policy
    layers = []
    prev = obs_dim
    for h in hidden_sizes:
        layers.extend([nn.Linear(prev, h), nn.ReLU()])
        prev = h
    layers.append(nn.Linear(prev, act_dim))
    policy = nn.Sequential(*layers)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    # baseline
    b_layers = []
    prev = obs_dim
    for h in hidden_sizes:
        b_layers.extend([nn.Linear(prev, h), nn.ReLU()])
        prev = h
    b_layers.append(nn.Linear(prev, 1))
    baseline = nn.Sequential(*b_layers)
    b_optimizer = optim.Adam(baseline.parameters(), lr=lr)

    episode_rewards = []
    for ep in range(1000):
        obs, _ = env.reset()
        log_probs, rewards_list, states = [], [], []
        done = False
        while not done:
            obs_t = torch.FloatTensor(obs)
            states.append(obs_t)
            logits = policy(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs, reward, terminated, truncated, _ = env.step(action.item())
            rewards_list.append(reward)
            done = terminated or truncated

        episode_rewards.append(sum(rewards_list))

        # compute returns
        returns = []
        G = 0
        for r in reversed(rewards_list):
            G = r + gamma * G
            returns.insert(0, G)
        returns_t = torch.FloatTensor(returns)
        if len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        log_probs_t = torch.stack(log_probs)
        states_t = torch.stack(states)
        values = baseline(states_t).squeeze(-1)
        advantages = returns_t - values.detach()
        policy_loss = -(log_probs_t * advantages).mean()
        value_loss = nn.functional.mse_loss(values, returns_t)

        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()
        b_optimizer.zero_grad()
        value_loss.backward()
        b_optimizer.step()

        if (ep + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  REINFORCE ep {ep+1}/1000, avg={avg:.2f}")

    env.close()
    return episode_rewards


def smooth(data, window=20):
    """Simple moving average."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid")


def plot_cumulative_rewards(all_rewards):
    """Plot cumulative rewards for all methods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Cumulative Rewards Over Episodes", fontsize=16, fontweight="bold")

    for ax, (name, rewards) in zip(axes.flatten(), all_rewards.items()):
        cumulative = np.cumsum(rewards)
        ax.plot(cumulative, color=COLORS[name], alpha=0.3, linewidth=0.5)
        smoothed_cum = smooth(cumulative, window=10)
        ax.plot(range(len(smoothed_cum)), smoothed_cum, color=COLORS[name], linewidth=2)
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Cumulative Reward")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "cumulative_rewards.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_episode_rewards(all_rewards):
    """Plot episode rewards (smoothed) for all methods on one chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Episode Rewards Over Training (Smoothed)", fontsize=16, fontweight="bold")

    for name, rewards in all_rewards.items():
        smoothed = smooth(rewards, window=30)
        ax.plot(smoothed, color=COLORS[name], linewidth=2, label=name)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (30-episode moving avg)")
    ax.legend(fontsize=12)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_convergence(all_rewards):
    """Plot episodes to converge for each method."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Stability and Convergence", fontsize=16, fontweight="bold")

    for ax, (name, rewards) in zip(axes.flatten(), all_rewards.items()):
        smoothed = smooth(rewards, window=20)
        ax.plot(rewards, color=COLORS[name], alpha=0.15, linewidth=0.5, label="Raw")
        ax.plot(range(len(smoothed)), smoothed, color=COLORS[name], linewidth=2, label="Smoothed (20)")
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "convergence.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_generalization(all_rewards_by_seed):
    """Plot generalization results across different seeds."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Generalization: Performance on Unseen Initial States", fontsize=16, fontweight="bold")

    methods = list(all_rewards_by_seed.keys())
    x = np.arange(len(methods))
    means = [np.mean(all_rewards_by_seed[m]) for m in methods]
    stds = [np.std(all_rewards_by_seed[m]) for m in methods]
    colors = [COLORS[m] for m in methods]

    bars = ax.bar(x, means, yerr=stds, capsize=8, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=13)
    ax.set_ylabel("Mean Reward (20 seeds)")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # add value labels
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f"{mean:.1f}", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "generalization.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_comparison_bar():
    """Bar chart comparing best mean reward per algorithm from CSVs."""
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")

    algorithms = {}
    # DQN
    with open(os.path.join(results_dir, "dqn_results.csv")) as f:
        rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: float(r["mean_reward"]))
        algorithms["DQN"] = (float(best["mean_reward"]), float(best["std_reward"]))

    # PPO, A2C
    with open(os.path.join(results_dir, "pg_results.csv")) as f:
        rows = list(csv.DictReader(f))
        for algo in ["PPO", "A2C"]:
            subset = [r for r in rows if r["algorithm"] == algo]
            best = max(subset, key=lambda r: float(r["mean_reward"]))
            algorithms[algo] = (float(best["mean_reward"]), float(best["std_reward"]))

    # REINFORCE
    with open(os.path.join(results_dir, "reinforce_results.csv")) as f:
        rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: float(r["mean_reward"]))
        algorithms["REINFORCE"] = (float(best["mean_reward"]), float(best["std_reward"]))

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Best Mean Reward per Algorithm (10 Hyperparameter Runs)",
                 fontsize=14, fontweight="bold")

    names = list(algorithms.keys())
    means = [algorithms[n][0] for n in names]
    stds = [algorithms[n][1] for n in names]
    colors = [COLORS[n] for n in names]
    x = np.arange(len(names))

    bars = ax.bar(x, means, yerr=stds, capsize=8, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=13)
    ax.set_ylabel("Mean Reward")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    for bar, mean in zip(bars, means):
        y_pos = bar.get_height() + 1 if mean >= 0 else bar.get_height() - 2
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{mean:.1f}", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "algorithm_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def evaluate_generalization():
    """Test best models on 20 unseen random seeds."""
    import torch
    from stable_baselines3 import DQN, PPO, A2C

    model_paths = {
        "DQN": ("models/dqn/dqn_run_6", DQN),
        "PPO": ("models/pg/ppo_run_9", PPO),
        "A2C": ("models/pg/a2c_run_8", A2C),
    }

    results = {}
    seeds = list(range(100, 120))  # 20 unseen seeds

    for name, (path, cls) in model_paths.items():
        full_path = os.path.join(os.path.dirname(__file__), "..", path)
        model = cls.load(full_path)
        rewards = []
        for seed in seeds:
            env = gym.make("CropMarket-v0")
            obs, _ = env.reset(seed=seed)
            total = 0
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, _ = env.step(action)
                total += r
                done = term or trunc
            rewards.append(total)
            env.close()
        results[name] = rewards
        print(f"  {name}: mean={np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")

    # REINFORCE
    from training.reinforce import PolicyNetwork
    full_path = os.path.join(os.path.dirname(__file__), "..", "models/pg/reinforce_run_1.pt")
    checkpoint = torch.load(full_path, map_location="cpu", weights_only=False)
    policy = PolicyNetwork(checkpoint["obs_dim"], checkpoint["act_dim"], checkpoint["hidden_sizes"])
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    rewards = []
    for seed in seeds:
        env = gym.make("CropMarket-v0")
        obs, _ = env.reset(seed=seed)
        total = 0
        done = False
        while not done:
            obs_t = torch.FloatTensor(obs)
            with torch.no_grad():
                dist = policy(obs_t)
                action = dist.sample().item()
            obs, r, term, trunc, _ = env.step(action)
            total += r
            done = term or trunc
        rewards.append(total)
        env.close()
    results["REINFORCE"] = rewards
    print(f"  REINFORCE: mean={np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")

    return results


def main():
    print("=" * 50)
    print("Generating report plots")
    print("=" * 50)

    # 1. Bar chart from existing CSV results
    print("\n1. Algorithm comparison bar chart...")
    plot_comparison_bar()

    # 2. Train with logging for training curves
    print("\n2. Training with episode logging...")
    all_rewards = {}

    for name, cls in [("DQN", DQN), ("PPO", PPO), ("A2C", A2C)]:
        all_rewards[name] = train_with_logging(name, cls, BEST_CONFIGS[name])

    all_rewards["REINFORCE"] = train_reinforce_with_logging()

    # 3. Plot training curves
    print("\n3. Generating training curve plots...")
    plot_episode_rewards(all_rewards)
    plot_cumulative_rewards(all_rewards)
    plot_convergence(all_rewards)

    # 4. Generalization test
    print("\n4. Testing generalization on unseen seeds...")
    gen_results = evaluate_generalization()
    plot_generalization(gen_results)

    print("\n" + "=" * 50)
    print("All plots saved to report/ directory")
    print("=" * 50)


if __name__ == "__main__":
    main()
