# Multi-Agent Reinforcement Learning Learning Lab

A progressive learning repository built around PettingZoo/MPE's `simple_spread_v3` environment and PyTorch.

## Learning path

| Stage | Script | Focus |
|---|---|---|
| 1. Environment interaction | `first_mpe.py` | Create a three-agent parallel environment, sample random actions, step the environment, and accumulate rewards. |
| 2. Actor-Critic walkthrough | `actor_demo.py` | Define Actor and Critic networks, sample categorical actions, record rewards and values, and calculate discounted returns and advantages. |
| 3. PPO training demo | `ppo_train_demo.py` | Collect per-agent rollouts, calculate returns, and perform clipped PPO policy updates with Actor/Critic optimizers. |

## Configuration in the PPO demo

- Environment: `simple_spread_v3`
- Agents: 3
- Maximum cycles per episode: 25
- Network hidden layer: 64 units
- Discount factor (`gamma`): 0.99
- PPO clipping range: 0.2
- Learning rate: 0.0003
- Training episodes: 100
- PPO update epochs per episode: 4

## Setup

Create and activate a Python environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the scripts from the repository root:

```bash
python first_mpe.py
python actor_demo.py
python ppo_train_demo.py
```

## Implementation scope

The PPO demo uses a shared Actor and Critic across the three agents. Each agent's local observation and trajectory are collected separately, then combined for the policy update.

This is a basic parameter-sharing multi-agent PPO demonstration. It is **not a full MAPPO implementation**: the current Critic takes each agent's 18-dimensional local observation as input rather than a centralized global state. The repository therefore does not claim a centralized-training/decentralized-execution (CTDE) critic.

The three Python scripts are preserved as supplied. The repository documents the current implementation and does not claim benchmark-level performance or convergence.

## Files

- `first_mpe.py` — random-action environment interaction.
- `actor_demo.py` — Actor-Critic walkthrough and return/advantage calculation.
- `ppo_train_demo.py` — basic PPO training loop.
