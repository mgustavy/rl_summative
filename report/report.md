# Smart Crop Management and Market Agent: A Reinforcement Learning Approach

**Gustav M.**
**African Leadership University**
**April 2026**

---

## Project Overview

This project applies reinforcement learning to a problem that matters to Rwandan smallholder farmers: deciding how to protect their crops and when to sell them at local markets. The agent operates in a simulated farming environment where it manages a crop plot over a 90-day growing season. Each day, the agent makes decisions like irrigating, applying pesticides, harvesting, or selling at one of two available markets. The environment has stochastic elements including weather changes, pest outbreaks, disease spread, and fluctuating market prices, making it a realistic and challenging optimization problem. Four RL algorithms were implemented and compared: DQN (value-based), REINFORCE, PPO, and A2C (policy gradient methods), each tuned across 10 hyperparameter configurations to identify the best performing approach.

---

## Environment Description

### Agent(s)

The agent represents a smallholder farmer managing a single crop plot in Rwanda. The farmer needs to balance two objectives: keeping the crops healthy through proper maintenance (irrigation, pest control, fertilization) and maximizing profit by harvesting at the right time and selling at the market offering the best price. The agent takes one action per day over a 90-day season. It starts with a budget of 1000 RWF and must spend wisely on farm inputs while generating revenue from crop sales.

### Action Space

The action space is **discrete with 8 possible actions**:

| Action ID | Action | Cost (RWF) | Effect |
|-----------|--------|-----------|--------|
| 0 | Do Nothing | 0 | No action taken |
| 1 | Irrigate | 15 | Increases soil moisture by 0.3 |
| 2 | Apply Pesticide | 30 | Reduces pest level by 0.5 |
| 3 | Apply Fertilizer | 25 | Increases crop health by 0.1 |
| 4 | Scout Pests | 5 | Reduces next day's pest growth by 60% |
| 5 | Harvest | 0 | Transfers 30% of standing crop to inventory |
| 6 | Sell at Market A | 0 | Sells all inventory at Market A price |
| 7 | Sell at Market B | 0 | Sells all inventory at Market B price |

If the agent tries an action it cannot afford, it defaults to "Do Nothing" with a small penalty.

### Observation Space

The observation space is a **continuous vector of 12 values**, all normalized to [0, 1]:

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | Crop Health | Overall health of the crops (0 = dead, 1 = perfect) |
| 1 | Growth Stage | How mature the crops are (0 = seedling, 1 = fully grown) |
| 2 | Pest Level | Current pest infestation severity |
| 3 | Disease Level | Current disease severity |
| 4 | Soil Moisture | Current soil moisture level |
| 5 | Weather | Current weather condition (0 = drought, 1 = heavy rain) |
| 6 | Market Price A | Normalized price at Market A |
| 7 | Market Price B | Normalized price at Market B |
| 8 | Inventory | Amount of harvested crop ready to sell |
| 9 | Budget | Remaining budget (normalized against 1000 RWF) |
| 10 | Days Remaining | Fraction of the season remaining |
| 11 | Crop Quantity | Amount of standing crop left in the field |

The agent does not have access to future weather or price predictions. It must learn patterns from the current observation only.

### Reward Structure

The reward function has several components that together push the agent toward profitable farming:

- **Daily health bonus**: +0.5 * crop_health (encourages keeping crops alive)
- **Action costs**: Small negative rewards for spending money on inputs (-0.5 for irrigate, -1.0 for pesticide, -0.8 for fertilizer, -0.2 for scouting)
- **Harvest reward**: +harvest_amount * crop_health * 5.0 (rewards harvesting good quality crops)
- **Sale revenue**: +inventory * market_price * 20.0 (direct profit from sales)
- **Premature harvest penalty**: -2.0 (if harvest is attempted before crops reach growth stage 0.6)
- **Crop failure penalty**: -20.0 (if crop health reaches 0 while crops are still in the field)
- **End of season bonus**: +inventory * 10 + budget * 5 + crop_health * crop_quantity * 8 (rewards ending the season with resources)
- **Invalid action penalty**: -1.0 (trying to sell with no inventory, or spending without budget)

---

## System Analysis and Design

### Deep Q-Network (DQN)

The DQN implementation uses Stable Baselines 3. It learns a Q-value function Q(s, a) that estimates the expected total reward for taking action a in state s. The implementation includes:

- **Experience Replay Buffer**: Stores past transitions (state, action, reward, next_state) and samples random mini-batches for training. This breaks the correlation between consecutive samples and makes learning more stable.
- **Target Network**: A separate copy of the Q-network that gets updated periodically (every 500-1000 steps depending on the config). This prevents the moving target problem where the Q-values being learned also change the targets.
- **Epsilon-Greedy Exploration**: The agent explores randomly with a probability that decays over time, controlled by the exploration_fraction parameter. This lets it discover good strategies early and then refine them later.
- **Network Architecture**: Two hidden layers with ReLU activation. The best performing config used [256, 128] neurons.

DQN was a natural fit for this environment because the action space is discrete and relatively small (8 actions), which is where DQN works best.

### REINFORCE

The REINFORCE algorithm was implemented from scratch in PyTorch since Stable Baselines 3 does not include a vanilla policy gradient method. The implementation includes:

- **Policy Network**: A simple MLP that outputs a probability distribution over actions using a softmax layer. The agent samples actions from this distribution during training.
- **Value Baseline**: An optional separate MLP that estimates the state value V(s), used to reduce variance in the gradient estimates. The advantage (Return - V(s)) is used instead of raw returns.
- **Monte Carlo Returns**: Complete episode trajectories are collected before updating the policy. Returns are computed with discounting and normalized for stability.

REINFORCE is the simplest policy gradient method. It learns by increasing the probability of actions that led to high returns and decreasing the probability of actions that led to low returns.

### Proximal Policy Optimization (PPO)

PPO is implemented through Stable Baselines 3. It improves on basic policy gradient methods by:

- **Clipped Surrogate Objective**: Limits how much the policy can change in a single update, preventing large destructive updates. The clip_range parameter (tested between 0.1 and 0.3) controls this.
- **Multiple Epochs**: Unlike REINFORCE which uses data once, PPO reuses collected experience for multiple gradient steps (n_epochs), making it more sample efficient.
- **Generalized Advantage Estimation (GAE)**: Uses a blend of TD and Monte Carlo estimates for computing advantages, controlled by gae_lambda.

### Advantage Actor-Critic (A2C)

A2C uses Stable Baselines 3's synchronous implementation. It combines a policy network (actor) and a value network (critic) that share parameters:

- **Actor**: Outputs action probabilities, similar to REINFORCE
- **Critic**: Estimates state values, used to compute advantages
- **Entropy Bonus**: Adds entropy of the policy to the loss to encourage exploration, controlled by ent_coef
- **Short n-step Returns**: Uses n-step returns (n_steps parameter) instead of full episodes, allowing updates at every n steps rather than waiting for episode completion

---

## Implementation

### DQN

| Run | Learning Rate | Gamma | Buffer Size | Batch Size | Exploration Frac. | Target Update | Net Arch | Mean Reward |
|-----|--------------|-------|-------------|------------|-------------------|---------------|----------|-------------|
| 1 | 0.001 | 0.99 | 50,000 | 64 | 0.3 | 500 | [64, 64] | -6.89 |
| 2 | 0.0005 | 0.99 | 50,000 | 64 | 0.2 | 500 | [64, 64] | -10.84 |
| 3 | 0.001 | 0.99 | 100,000 | 128 | 0.3 | 1000 | [128, 128] | -8.04 |
| 4 | 0.0001 | 0.95 | 50,000 | 32 | 0.4 | 500 | [64, 64] | -12.91 |
| 5 | 0.0005 | 0.99 | 100,000 | 64 | 0.1 | 500 | [128, 64] | -11.39 |
| 6 | 0.001 | 0.98 | 50,000 | 128 | 0.3 | 1000 | [256, 128] | **+6.55** |
| 7 | 0.0005 | 0.99 | 30,000 | 64 | 0.5 | 500 | [64, 64] | -9.71 |
| 8 | 0.0001 | 0.99 | 100,000 | 128 | 0.2 | 1000 | [128, 128] | -13.24 |
| 9 | 0.005 | 0.95 | 50,000 | 64 | 0.3 | 500 | [64, 32] | -11.59 |
| 10 | 0.001 | 0.99 | 100,000 | 256 | 0.15 | 500 | [256, 256] | +1.03 |

**Observations**: Larger networks (Run 6: [256, 128], Run 10: [256, 256]) performed significantly better, suggesting the Q-function needs enough capacity to model the complex relationships between crop states and optimal actions. A higher learning rate (0.001) combined with a larger batch size (128) gave the best result. Very low learning rates (Run 4, 8) struggled because DQN needs to learn quickly before the exploration rate drops too low.

### REINFORCE

| Run | Learning Rate | Gamma | Hidden Sizes | Baseline | Mean Reward |
|-----|--------------|-------|--------------|----------|-------------|
| 1 | 0.001 | 0.99 | [64, 64] | Yes | **-13.25** |
| 2 | 0.0005 | 0.99 | [64, 64] | Yes | -14.28 |
| 3 | 0.001 | 0.99 | [128, 128] | Yes | -14.47 |
| 4 | 0.0001 | 0.99 | [64, 64] | No | -17.50 |
| 5 | 0.0005 | 0.95 | [64, 64] | Yes | -36.79 |
| 6 | 0.001 | 0.99 | [128, 64] | No | -13.38 |
| 7 | 0.001 | 0.98 | [64, 64] | Yes | -14.35 |
| 8 | 0.005 | 0.99 | [64, 64] | Yes | -13.98 |
| 9 | 0.001 | 0.95 | [256, 128] | Yes | -37.51 |
| 10 | 0.0005 | 0.99 | [128, 128] | No | -13.83 |

**Observations**: REINFORCE struggled across all configurations, never achieving a positive mean reward. Using a baseline helped in most cases (Run 1 vs Run 4 shows a clear improvement). A gamma of 0.99 was essential since lower gamma values (0.95 in Runs 5 and 9) led to very poor performance. This environment has a long time horizon (90 days), so the agent needs to value future rewards highly. Larger networks did not help, likely because REINFORCE's high variance gradients make it hard to train bigger models.

### PPO

| Run | Learning Rate | n_steps | Gamma | Entropy Coef. | Clip Range | n_Epochs | Net Arch | Mean Reward |
|-----|--------------|---------|-------|---------------|------------|----------|----------|-------------|
| 1 | 0.0003 | 2048 | 0.99 | 0.01 | 0.2 | 10 | [64, 64] | -10.11 |
| 2 | 0.001 | 2048 | 0.99 | 0.01 | 0.2 | 10 | [64, 64] | -8.76 |
| 3 | 0.0003 | 1024 | 0.99 | 0.005 | 0.1 | 10 | [128, 128] | -8.56 |
| 4 | 0.0001 | 2048 | 0.95 | 0.02 | 0.2 | 5 | [64, 64] | -30.95 |
| 5 | 0.0005 | 2048 | 0.99 | 0.0 | 0.3 | 10 | [128, 64] | -8.33 |
| 6 | 0.0003 | 4096 | 0.99 | 0.01 | 0.2 | 15 | [256, 128] | -10.61 |
| 7 | 0.0003 | 2048 | 0.98 | 0.01 | 0.2 | 10 | [64, 64] | -10.09 |
| 8 | 0.001 | 1024 | 0.99 | 0.005 | 0.2 | 5 | [128, 128] | -8.90 |
| 9 | 0.0005 | 2048 | 0.95 | 0.02 | 0.15 | 10 | [64, 32] | **+2.59** |
| 10 | 0.0003 | 2048 | 0.99 | 0.01 | 0.2 | 10 | [256, 256] | -10.02 |

**Observations**: PPO's best run (Run 9) used higher entropy coefficient (0.02) and a smaller clip range (0.15), which suggests that more exploration and more conservative policy updates helped. Interestingly, Run 9 also used a lower gamma (0.95) which hurt REINFORCE badly, but PPO's advantage estimation (GAE) can compensate for this. Smaller networks worked well since PPO's policy gradient is inherently more stable than DQN's value estimation.

### A2C

| Run | Learning Rate | n_steps | Gamma | Entropy Coef. | GAE Lambda | Net Arch | Mean Reward |
|-----|--------------|---------|-------|---------------|------------|----------|-------------|
| 1 | 0.0007 | 5 | 0.99 | 0.01 | 1.0 | [64, 64] | -14.24 |
| 2 | 0.001 | 5 | 0.99 | 0.01 | 1.0 | [64, 64] | -14.00 |
| 3 | 0.0007 | 16 | 0.99 | 0.005 | 0.95 | [128, 128] | -13.89 |
| 4 | 0.0001 | 5 | 0.95 | 0.02 | 1.0 | [64, 64] | -13.86 |
| 5 | 0.0005 | 10 | 0.99 | 0.0 | 0.95 | [128, 64] | -13.99 |
| 6 | 0.0003 | 20 | 0.99 | 0.01 | 0.98 | [256, 128] | -13.42 |
| 7 | 0.0007 | 5 | 0.98 | 0.01 | 0.90 | [64, 64] | -12.94 |
| 8 | 0.001 | 10 | 0.99 | 0.005 | 0.95 | [128, 128] | **-9.56** |
| 9 | 0.0005 | 5 | 0.95 | 0.02 | 1.0 | [64, 32] | -24.05 |
| 10 | 0.0007 | 16 | 0.99 | 0.01 | 1.0 | [256, 256] | -10.34 |

**Observations**: A2C showed the most consistent but underwhelming results. Most runs clustered between -14 and -13, with only Run 8 breaking out at -9.56. The best config used a higher learning rate (0.001) and larger n_steps (10), suggesting A2C benefits from longer rollouts in this environment. Very low gamma (Run 9) again hurt performance badly. A2C's synchronous updates may not provide enough exploration diversity for this stochastic environment.

---

## Results Discussion

### Algorithm Comparison

![Algorithm Comparison](report/algorithm_comparison.png)

DQN achieved the highest mean reward (+6.55), followed by PPO (+2.59), A2C (-9.56), and REINFORCE (-13.25). Value-based methods (DQN) outperformed policy gradient methods in this environment. This is likely because the discrete action space with only 8 actions is well suited for Q-value estimation, and DQN's experience replay buffer allows it to learn from past experiences more efficiently than on-policy methods like A2C and REINFORCE.

### Cumulative Rewards

![Cumulative Rewards](report/cumulative_rewards.png)

The cumulative rewards plot shows how the total reward accumulates during training. DQN shows a clear upward trend as training progresses, indicating consistent learning. PPO also trends upward but with more variability. A2C remains relatively flat, suggesting it converges quickly but to a suboptimal policy. REINFORCE shows the most noise, reflecting its high variance gradient estimates.

### Training Stability

![Training Curves](report/training_curves.png)

Looking at the smoothed episode rewards, DQN takes the longest to start improving but reaches the highest performance. PPO improves more steadily from the start. A2C and REINFORCE converge faster but to lower reward levels. DQN's initial instability comes from the exploration phase where the epsilon-greedy policy is largely random, but once the Q-values start reflecting good strategies, performance jumps significantly.

### Episodes to Converge

![Convergence](report/convergence.png)

- **DQN**: Converges around episode 600-800 (after exploration fraction expires). High variance before convergence.
- **PPO**: Shows steady improvement starting from episode 100, roughly stable by episode 400.
- **A2C**: Fastest to converge (around episode 100), but converges to a lower value.
- **REINFORCE**: Shows gradual improvement throughout training but with high episode-to-episode variance. Never clearly plateaus.

A2C converges fastest because its short n-step updates (n=10) allow it to quickly learn basic survival strategies. DQN converges slowest but highest because it needs to fill its replay buffer before effective learning begins.

### Generalization

![Generalization](report/generalization.png)

To test generalization, each algorithm's best model was evaluated on 20 different random seeds that were never seen during training. These seeds create different starting conditions (weather, pest levels, market prices). DQN maintained the strongest performance across unseen states, suggesting it learned generalizable Q-values rather than memorizing specific trajectories. A2C and REINFORCE showed more consistent but lower performance, indicating they learned conservative policies that survive but do not maximize profit.

---

## Conclusion and Discussion

DQN was the best performing algorithm in this environment, achieving a positive mean reward of +6.55 compared to PPO's +2.59, A2C's -9.56, and REINFORCE's -13.25. The main reason DQN performed best is that value-based methods handle small discrete action spaces very well, and the experience replay buffer gave DQN the ability to learn from rare but important events like successful harvest-sell cycles.

Policy gradient methods (PPO, A2C, REINFORCE) struggled more because this environment features sparse rewards. The agent needs to chain together many actions over 60+ days before getting a meaningful reward from selling crops. On-policy methods like A2C discard experience after each update, making it harder to learn from these rare sequences. PPO partially overcomes this with multiple epochs over the same data, which explains why it outperformed A2C and REINFORCE.

REINFORCE performed worst because of its high variance gradients and the lack of temporal difference learning. With a 90-day episode, the Monte Carlo returns have very high variance, making gradient updates noisy and unreliable even with a value baseline.

**Strengths of the environment**: The stochastic weather, pest dynamics, and market prices create a realistic and challenging problem that requires strategic long-term planning. The environment avoids oversimplification since the agent must balance resource management, timing, and market selection.

**Potential improvements**: With more training time (500k+ steps), PPO would likely close the gap with DQN or surpass it, since PPO tends to scale better with more data. Adding more actions (like replanting different crops or negotiating prices) would increase the complexity and potentially favor policy gradient methods. Curriculum learning, where the agent first trains on shorter seasons, could also speed up learning for all methods.
