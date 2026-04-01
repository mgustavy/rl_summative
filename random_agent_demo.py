"""
Random Agent Demo — shows the agent taking random actions in the
CropMarketEnv with pygame rendering.  No trained model is used.

Usage:
    python random_agent_demo.py
"""

import time

import gymnasium as gym
import environment  # noqa: F401  — triggers env registration


def main():
    env = gym.make("CropMarket-v0", render_mode="human")

    # Slow down the renderer so we can actually watch
    env.unwrapped.metadata["render_fps"] = 3  # 3 frames per second

    obs, info = env.reset(seed=42)

    print("=" * 50)
    print("Random Agent Demo — CropMarket-v0")
    print("Close the pygame window or press Ctrl+C to stop")
    print("=" * 50)

    total_reward = 0.0
    done = False
    step_count = 0

    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step_count += 1

        # Print every action so you can follow along
        print(f"Day {info['day']:3d} | Action: {env.unwrapped.ACTION_NAMES[action]:18s} | "
              f"Reward: {reward:+7.2f} | Total: {total_reward:+8.2f} | "
              f"Budget: {info['budget_actual']:.0f} RWF")

    print(f"\n--- Episode finished after {step_count} days ---")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total revenue: {info['total_revenue']:.2f}")

    # Keep the window open so you can see the final state
    print("\nWindow will stay open for 15 seconds (or close it manually)...")
    try:
        time.sleep(15)
    except KeyboardInterrupt:
        pass
    env.close()


if __name__ == "__main__":
    main()
