# Smart Crop Management & Market Agent — RL Summative

A reinforcement learning project that trains an agent to manage a Rwandan smallholder farm: protecting crops from pests and disease while optimizing market sales over a 90-day growing season.

## Mission

Connecting Rwandan smallholder farmers to markets and giving them tools to protect their crops, using technology they can actually use.

## Environment

The **CropMarket-v0** environment simulates daily farming decisions:

- **12-dimensional observation**: crop health, growth stage, pest level, disease level, soil moisture, weather, market prices (2 markets), inventory, budget, days remaining, standing crop quantity
- **8 discrete actions**: do nothing, irrigate, apply pesticide, apply fertilizer, scout pests, harvest, sell at Market A, sell at Market B
- **Dynamics**: stochastic weather, pest/disease spread, market price fluctuation
- **Season**: 90 days, starting from planting to end-of-season

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Random Agent Demo (no training)
```bash
python random_agent_demo.py
```

### 2. Train Models

```bash
# DQN (10 hyperparameter runs)
python training/dqn_training.py

# PPO + A2C (10 runs each)
python training/pg_training.py

# REINFORCE (10 runs)
python training/reinforce.py
```

Quick smoke test (1 config each):
```bash
python training/dqn_training.py --smoke-test
python training/pg_training.py --smoke-test
python training/reinforce.py --smoke-test
```

### 3. Run Best Agent
```bash
python main.py
```

Or specify a model:
```bash
python main.py --model models/dqn/dqn_run_1 --algo DQN
python main.py --model models/pg/ppo_run_3 --algo PPO
python main.py --model models/pg/reinforce_run_1.pt --algo REINFORCE
```

## Project Structure

```
project_root/
├── environment/
│   ├── custom_env.py            # Custom Gymnasium environment
│   ├── rendering.py             # Pygame visualization
│   └── __init__.py              # Environment registration
├── training/
│   ├── dqn_training.py          # DQN training (SB3)
│   ├── pg_training.py           # PPO + A2C training (SB3)
│   └── reinforce.py             # REINFORCE training (custom PyTorch)
├── models/
│   ├── dqn/                     # Saved DQN models
│   └── pg/                      # Saved policy gradient models
├── results/                     # Training results CSVs
├── main.py                      # Run best agent with visualization
├── random_agent_demo.py         # Random agent demo
├── requirements.txt             # Dependencies
└── README.md
```

## Algorithms

| Algorithm | Type | Library |
|-----------|------|---------|
| DQN | Value-Based | Stable Baselines 3 |
| PPO | Policy Gradient | Stable Baselines 3 |
| A2C | Actor-Critic | Stable Baselines 3 |
| REINFORCE | Policy Gradient | Custom (PyTorch) |

Each algorithm is trained with **10 different hyperparameter configurations** for objective comparison.
