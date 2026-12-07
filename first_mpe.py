from mpe2 import simple_spread_v3

env = simple_spread_v3.parallel_env(
    N=3,
    max_cycles=25
)

observations, infos = env.reset(seed=42)

total_rewards = {
    agent: 0.0
    for agent in env.agents
}

step = 0

while env.agents:

    actions = {
        agent: env.action_space(agent).sample()
        for agent in env.agents
    }

    observations, rewards, terminations, truncations, infos = env.step(actions)

    for agent, reward in rewards.items():
        total_rewards[agent] += reward

    step += 1

print("Episode steps:", step)
print("Total rewards:", total_rewards)

env.close()
