import os
import argparse
import time
import numpy as np
import torch
import gym
import gym_airsim
import gym_airsim.envs 
import datetime
from DQN import DQN_agent
from utils import flatten_obs, probe_state_dim, linear_epsilon
from torch.utils.tensorboard import SummaryWriter
# bikin nama unik pakai timestamp
import os

def make_logdir(base_dir="tb_logs", prefix="tb_log"):
    os.makedirs(base_dir, exist_ok=True)
    idx = 0
    while True:
        folder_name = f"{prefix}{idx}"
        full_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(full_path):
            os.makedirs(full_path)
            return full_path
        idx += 1

log_dir = make_logdir()
print("Log folder:", log_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'test'], default='test')
    parser.add_argument('--env-name', type=str, default='AirSimEnv-v42')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--buffer-size', type=int, default=int(1e5))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lr', type=float, default=2.5e-4)
    parser.add_argument('--double', action='store_true')
    parser.add_argument('--duel', action='store_true')
    parser.add_argument('--net-width', type=int, default=256)
    parser.add_argument('--eps-start', type=float, default=1.0)
    parser.add_argument('--eps-end', type=float, default=0.1)
    parser.add_argument('--eps-decay-steps', type=int, default=100000)
    parser.add_argument('--save-every', type=int, default=50000)
    parser.add_argument('--weights-tag', type=str, default='latest')
    parser.add_argument('--model-dir', type=str, default='./model')
    
    args = parser.parse_args()
    writer = SummaryWriter(log_dir=log_dir)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dvc = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Using device:", dvc)

    env = gym.make(args.env_name)
    try:
        env.seed(args.seed)
    except:
        pass

    state_dim = probe_state_dim(env)
    action_dim = env.action_space.n

    agent = DQN_agent(
        state_dim=state_dim,
        action_dim=action_dim,
        net_width=args.net_width,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        Double=args.double,
        Duel=args.duel,
        device=dvc,
        buffer_size=args.buffer_size,
        goal_dim=2 
    )

    total_steps = 0
    # best_reward = -1e18

    if args.mode == 'test':
        agent.load("DQN", args.env_name, args.weights_tag, out_dir=args.model_dir)
        for ep in range(args.episodes):
            obs = env.reset()
            s = flatten_obs(obs)
            ep_ret, ep_len = 0.0, 0
            while True:
                a = agent.select_action(s, deterministic=True)
                obs2, r, done, _ = env.step(a)
                s = flatten_obs(obs2)
                ep_ret += float(r)
                ep_len += 1
                if done or ep_len >= args.max_steps:
                    print(f"[TEST] Ep {ep} | Return {ep_ret:.2f} | Len {ep_len}")
                    break
        
        return
    if args.weights_tag != "latest":
        try:
            agent.load("DQN", args.env_name, args.weights_tag, out_dir=args.model_dir)
            print(f"Loaded baseline model {args.weights_tag}, continue training...")
        except:
            print("No baseline model found, starting fresh.")

    start_time = time.time()
    for ep in range(args.episodes):
        obs = env.reset()
        s = flatten_obs(obs)
        ep_ret, ep_len = 0.0, 0        
        while True:
            agent.exp_noise = linear_epsilon(total_steps, args.eps_start, args.eps_end, args.eps_decay_steps)
            a = agent.select_action(s, deterministic=False)

            obs2, r, done, _ = env.step(a)
            s2 = flatten_obs(obs2)

            a_t = torch.tensor([[a]], dtype=torch.long, device=dvc)
            r_t = torch.tensor([[float(r)]], dtype=torch.float, device=dvc)
            dw_t = torch.tensor([[bool(done)]], dtype=torch.bool, device=dvc)
            agent.replay_buffer.add(s, a_t, r_t, s2, dw_t)

            s = s2
            ep_ret += float(r)
            ep_len += 1
            total_steps += 1

            if total_steps > args.warmup_steps and agent.replay_buffer.size >= args.batch_size:
                loss = agent.train_step()
                writer.add_scalar("Loss/train", loss, total_steps)

            if args.save_every > 0 and total_steps % args.save_every == 0:
                agent.save("DQN", args.env_name, f"steps{total_steps}", out_dir=args.model_dir)

            if done or ep_len >= args.max_steps:
                dur = time.time() - start_time
                print(f"[TRAIN] Ep {ep} | Return {ep_ret:.2f} | Len {ep_len} | "
                      f"Eps {agent.exp_noise:.3f} | Steps {total_steps} | Time {dur/60:.1f}m")
                
                writer.add_scalar("Episode/Length", ep_len, ep)
                writer.add_scalar("Policy/Epsilon", agent.exp_noise, total_steps)
                writer.add_scalar("Episode/Return", ep_ret, ep)            
                
                agent.save("DQN", args.env_name, f"ep{ep}", out_dir=args.model_dir)
                break

    agent.save("DQN", args.env_name, "final", out_dir=args.model_dir)

    writer.close()

if __name__ == "__main__":
    main()
