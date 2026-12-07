import torch
import torch.nn as nn
from torch.distributions import Categorical
from mpe2 import simple_spread_v3


# ==========================================
# 0. 基础设置
# ==========================================

torch.manual_seed(42)

gamma = 0.99
clip_epsilon = 0.2
learning_rate = 0.0003

num_episodes = 100
ppo_epochs = 4


# ==========================================
# 1. 定义 Actor
# ==========================================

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


# ==========================================
# 2. 定义 Critic
# ==========================================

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


# ==========================================
# 3. 创建网络
# ==========================================

actor = Actor()
critic = Critic()


# ==========================================
# 4. 创建 Optimizer
# ==========================================

actor_optimizer = torch.optim.Adam(
    actor.parameters(),
    lr=learning_rate
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=learning_rate
)


# ==========================================
# 5. 开始训练很多个 Episode
# ==========================================

for episode in range(num_episodes):

    # 每个 Episode 都创建一个新环境
    env = simple_spread_v3.parallel_env(
        N=3,
        max_cycles=25
    )

    observations, infos = env.reset(
        seed=42 + episode
    )

    initial_agents = list(env.agents)

    # --------------------------------------
    # 给每个 Agent 创建自己的轨迹记录
    # --------------------------------------

    trajectories = {}

    for agent in initial_agents:

        trajectories[agent] = {
            "obs": [],
            "actions": [],
            "old_log_probs": [],
            "rewards": []
        }

    # ======================================
    # 6. Rollout
    # ======================================

    while env.agents:

        current_agents = list(env.agents)

        actions = {}

        for agent in current_agents:

            obs = observations[agent]

            obs_tensor = torch.tensor(
                obs,
                dtype=torch.float32
            )

            # Actor 输出动作分数
            scores = actor(obs_tensor)

            # 分数 -> 概率
            probs = torch.softmax(
                scores,
                dim=-1
            )

            distribution = Categorical(probs)

            # 采样动作
            action = distribution.sample()

            # 记录旧策略的 log probability
            old_log_prob = distribution.log_prob(
                action
            )

            actions[agent] = action.item()

            # 保存 rollout 数据
            trajectories[agent]["obs"].append(
                obs_tensor
            )

            trajectories[agent]["actions"].append(
                action.item()
            )

            trajectories[agent]["old_log_probs"].append(
                old_log_prob.item()
            )

        # ----------------------------------
        # Environment 前进一步
        # ----------------------------------

        observations, rewards, terminations, truncations, infos = env.step(
            actions
        )

        # ----------------------------------
        # 保存 Reward
        # ----------------------------------

        for agent in current_agents:

            trajectories[agent]["rewards"].append(
                rewards[agent]
            )

    env.close()


    # ======================================
    # 7. Reward -> Return
    # ======================================

    all_obs = []
    all_actions = []
    all_old_log_probs = []
    all_returns = []

    episode_total_reward = 0.0

    for agent in initial_agents:

        rewards = trajectories[agent]["rewards"]

        returns = []

        G = 0.0

        # 从最后一步往前算 Return
        for reward in reversed(rewards):

            G = reward + gamma * G

            returns.insert(
                0,
                G
            )

        all_obs.extend(
            trajectories[agent]["obs"]
        )

        all_actions.extend(
            trajectories[agent]["actions"]
        )

        all_old_log_probs.extend(
            trajectories[agent]["old_log_probs"]
        )

        all_returns.extend(
            returns
        )

        episode_total_reward += sum(rewards)


    # ======================================
    # 8. 转成 PyTorch Tensor
    # ======================================

    obs_batch = torch.stack(
        all_obs
    )

    action_batch = torch.tensor(
        all_actions,
        dtype=torch.long
    )

    old_log_prob_batch = torch.tensor(
        all_old_log_probs,
        dtype=torch.float32
    )

    return_batch = torch.tensor(
        all_returns,
        dtype=torch.float32
    )


    # ======================================
    # 9. PPO Update
    # ======================================

    for _ in range(ppo_epochs):

        # ----------------------------------
        # 9.1 Critic 预测 Value
        # ----------------------------------

        values = critic(
            obs_batch
        ).squeeze(-1)

        # Advantage
        advantages = (
            return_batch - values.detach()
        )

        # Advantage 标准化
        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std() + 1e-8
        )


        # ----------------------------------
        # 9.2 Actor 重新计算 new log_prob
        # ----------------------------------

        new_scores = actor(
            obs_batch
        )

        new_probs = torch.softmax(
            new_scores,
            dim=-1
        )

        new_distribution = Categorical(
            new_probs
        )

        new_log_probs = new_distribution.log_prob(
            action_batch
        )


        # ----------------------------------
        # 9.3 PPO Ratio
        # ----------------------------------

        ratio = torch.exp(
            new_log_probs - old_log_prob_batch
        )


        # ----------------------------------
        # 9.4 PPO Clipping
        # ----------------------------------

        unclipped = (
            ratio * advantages
        )

        clipped_ratio = torch.clamp(
            ratio,
            1 - clip_epsilon,
            1 + clip_epsilon
        )

        clipped = (
            clipped_ratio * advantages
        )


        # ----------------------------------
        # 9.5 Actor Loss
        # ----------------------------------

        actor_loss = -torch.min(
            unclipped,
            clipped
        ).mean()


        # ----------------------------------
        # 9.6 Critic Loss
        # ----------------------------------

        critic_loss = (
            (values - return_batch) ** 2
        ).mean()


        # ==================================
        # 10. 更新 Actor
        # ==================================

        actor_optimizer.zero_grad()

        actor_loss.backward()

        actor_optimizer.step()


        # ==================================
        # 11. 更新 Critic
        # ==================================

        critic_optimizer.zero_grad()

        critic_loss.backward()

        critic_optimizer.step()


    # ======================================
    # 12. 打印训练进度
    # ======================================

    average_reward = (
        episode_total_reward
        / len(initial_agents)
    )

    if (
        episode == 0
        or (episode + 1) % 10 == 0
    ):

        print(
            f"Episode {episode + 1:3d} | "
            f"Average Reward: {average_reward:8.3f} | "
            f"Actor Loss: {actor_loss.item():8.4f} | "
            f"Critic Loss: {critic_loss.item():8.4f}"
        )


print("\nTraining finished")
