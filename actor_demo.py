import torch
import torch.nn as nn
from torch.distributions import Categorical
from mpe2 import simple_spread_v3


# =========================
# 0. 基础设置
# =========================

torch.manual_seed(42)

# 折扣因子
gamma = 0.99


# =========================
# 1. 创建环境
# =========================

env = simple_spread_v3.parallel_env(
    N=3,
    max_cycles=25
)

observations, infos = env.reset(seed=42)


# =========================
# 2. 定义 Actor
# =========================

class Actor(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(18, 64),
            nn.ReLU(),
            nn.Linear(64, 5)
        )

    def forward(self, obs):
        return self.network(obs)


# =========================
# 3. 定义 Critic
# =========================

class Critic(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(18, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, obs):
        return self.network(obs)


# =========================
# 4. 创建 Actor 和 Critic
# =========================

actor = Actor()
critic = Critic()


# =========================
# 5. 创建记录容器
# =========================

total_rewards = {
    agent: 0.0
    for agent in env.agents
}

# 保存每一步的 Reward
reward_history = {
    agent: []
    for agent in env.agents
}

# 保存 Critic 每一步预测的 Value
value_history = {
    agent: []
    for agent in env.agents
}

step = 0


# =========================
# 6. 跑完整 Episode
# =========================

while env.agents:

    actions = {}
    log_probs = {}
    values = {}

    # 复制当前 Agent 列表
    current_agents = list(env.agents)

    # -------------------------
    # 每个 Agent 做决策
    # -------------------------

    for agent in current_agents:

        obs = observations[agent]

        obs_tensor = torch.tensor(
            obs,
            dtype=torch.float32
        )

        # Actor：
        # Observation -> Action scores
        scores = actor(obs_tensor)

        # Critic：
        # Observation -> Value
        value = critic(obs_tensor)

        values[agent] = value.item()

        # Action scores -> probabilities
        probs = torch.softmax(
            scores,
            dim=-1
        )

        distribution = Categorical(probs)

        # 按概率采样动作
        action = distribution.sample()

        # 记录当时的 log probability
        log_prob = distribution.log_prob(action)

        actions[agent] = action.item()
        log_probs[agent] = log_prob.item()

    # -------------------------
    # 环境向前推进一步
    # -------------------------

    observations, rewards, terminations, truncations, infos = env.step(actions)

    # -------------------------
    # 保存 Reward
    # -------------------------

    for agent, reward in rewards.items():

        total_rewards[agent] += reward

        reward_history[agent].append(
            reward
        )

    # -------------------------
    # 保存 Value
    # -------------------------

    for agent, value in values.items():

        value_history[agent].append(
            value
        )

    # -------------------------
    # 只打印前 3 步
    # -------------------------

    if step < 3:

        print(f"\nStep {step + 1}")

        print("Actions:")
        print(actions)

        print("Log probs:")
        print(log_probs)

        print("Values:")
        print(values)

        print("Rewards:")
        print(dict(rewards))

    step += 1


# =========================
# 7. Episode 结束
# =========================

print("\nEpisode finished")

print("Episode steps:")
print(step)

print("Total rewards:")
print(total_rewards)


# =========================
# 8. 计算 Return
# =========================

returns_history = {}

for agent in reward_history:

    returns = []

    # G 表示从当前时刻开始的 Return
    G = 0.0

    # 从 Episode 最后一步往前算
    for reward in reversed(
        reward_history[agent]
    ):

        G = reward + gamma * G

        returns.insert(
            0,
            G
        )

    returns_history[agent] = returns


# =========================
# 9. 计算 Advantage
# =========================

advantages_history = {}

for agent in returns_history:

    advantages = []

    for ret, value in zip(
        returns_history[agent],
        value_history[agent]
    ):

        advantage = ret - value

        advantages.append(
            advantage
        )

    advantages_history[agent] = advantages


# =========================
# 10. 查看 agent_0 前 5 步
# =========================

print("\n=========================")
print("agent_0: Reward / Return / Value / Advantage")
print("=========================")

for i in range(5):

    print(f"\nStep {i + 1}")

    print(
        "Reward:",
        reward_history["agent_0"][i]
    )

    print(
        "Return:",
        returns_history["agent_0"][i]
    )

    print(
        "Value:",
        value_history["agent_0"][i]
    )

    print(
        "Advantage:",
        advantages_history["agent_0"][i]
    )


# =========================
# 11. 关闭环境
# =========================

env.close()
