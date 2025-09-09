import torch
import gym
from utils import flatten_obs, probe_state_dim
from DQN import DQN_agent
from PPO import PPO_discrete
from Q_learning import QLearningAgentNN
from SACD_agent import SACD_agent

AGENT_MAP = {
    "dqn": DQN_agent,
    "ppo": PPO_discrete,
    "q": QLearningAgentNN,
    "sacd": SACD_agent
}

MODEL_PATHS = {
    "dqn": "./model/dqn_final.pth",
    "ppo": "./model/ppo_final.pth",
    "q": "./model/q_net_final.pth",
    "sacd": "./model/sacd_actor_final_AirSimEnv-v42.pth"  # plus critic
}

agent_name = "dqn"  # ganti sesuai agent
env_name = "AirSimEnv-v42"
episodes = 5

env = gym.make(env_name)
state_dim = probe_state_dim(env)
action_dim = env.action_space.n

# buat agent instance
agent_cls = AGENT_MAP[agent_name]
if agent_name == "sacd":
    agent = agent_cls(state_dim=state_dim, action_dim=action_dim, hid_shape=256, lr=3e-4,
                      gamma=0.99, alpha=0.2, adaptive_alpha=False, batch_size=64, dvc="cpu")
else:
    agent = agent_cls(state_dim=state_dim, action_dim=action_dim)  # sesuaikan init

# load model
if agent_name == "sacd":
    agent.load("final", env_name)
elif agent_name == "q":
    agent.load(MODEL_PATHS[agent_name])
else:
    agent.load("DQN", env_name, "final")  # atau PPO_discrete load

# test loop
for ep in range(episodes):
    state = flatten_obs(env.reset())
    ep_ret, ep_len, done = 0.0, 0, False
    while not done and ep_len < 2000:
        if agent_name in ["ppo", "sacd"]:
            action = agent.select_action(state, deterministic=True)
        else:
            action = agent.select_action(state)
        next_state, reward, done, _ = env.step(action)
        state = flatten_obs(next_state)
        ep_ret += reward
        ep_len += 1
    print(f"[TEST] Ep {ep} | Return {ep_ret:.2f} | Len {ep_len}")
