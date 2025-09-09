import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from replay_buffer import HERReplayBuffer, EpisodeBuffer
from utils import GoalEnvAdapter

def build_net(layer_shape, activation, output_activation):
    layers = []
    for j in range(len(layer_shape) - 1):
        act = activation if j < len(layer_shape) - 2 else output_activation
        layers += [nn.Linear(layer_shape[j], layer_shape[j + 1]), act()]
    return nn.Sequential(*layers)

class Q_Net(nn.Module):
    def __init__(self, state_dim, action_dim, hid_shape):
        super().__init__()
        layers = [state_dim] + list(hid_shape) + [action_dim]
        self.Q = build_net(layers, nn.ReLU, nn.Identity)

    def forward(self, s):
        return self.Q(s)

class Duel_Q_Net(nn.Module):
    def __init__(self, state_dim, action_dim, hid_shape):
        super().__init__()
        layers = [state_dim] + list(hid_shape)
        self.hidden = build_net(layers, nn.ReLU, nn.ReLU)
        self.V = nn.Linear(hid_shape[-1], 1)
        self.A = nn.Linear(hid_shape[-1], action_dim)

    def forward(self, s):
        s = self.hidden(s)
        adv = self.A(s)
        val = self.V(s)
        return val + (adv - adv.mean(dim=-1, keepdim=True))

class DQN_agent:
    def __init__(self, state_dim, action_dim, device="cuda", buffer_size=int(1e5),
                 Duel=True, net_width=256, lr=1e-3, gamma=0.99, tau=0.005, batch_size=64,
                 exp_noise=0.1, Double=True, use_her=True, her_k=4, goal_dim=2):

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.exp_noise = exp_noise
        self.Double = Double
        self.use_her = use_her
        self.her_k = her_k
        self.goal_dim = goal_dim

        self.replay_buffer = HERReplayBuffer(state_dim, device, goal_dim=goal_dim, max_size=buffer_size)
        self._ep = EpisodeBuffer()
        self._adapter = GoalEnvAdapter()

        NetClass = Duel_Q_Net if Duel else Q_Net
        self.q_net = NetClass(state_dim, action_dim, (net_width, net_width)).to(device)
        self.q_target = copy.deepcopy(self.q_net)
        for p in self.q_target.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def start_episode(self):
        self._ep.clear()

    def store_transition(self, s, a, r, s_next, done, info, env):
        ag = info['achieved_goal']
        dg = info['desired_goal']
        s_g = np.concatenate([s, dg])
        s_next_g = np.concatenate([s_next, dg])

        self._ep.add(s_g, a, r, s_next_g, done, info, ag, dg, ag)

        if len(self._ep) >= 2:
            self._ep.ag_next[-2] = ag

        if not self.use_her:
            self.replay_buffer.add(
                s_g,
                torch.tensor([a]).clone().detach(),
                torch.tensor([r], dtype=torch.float32).clone().detach(),
                s_next_g,
                torch.tensor([done]).clone().detach()
            )

    def end_episode(self):
        if len(self._ep) == 0:
            return

        self.replay_buffer.add_episode(self._ep, reward_func=self._adapter.sparse_reward)

        for i in range(len(self._ep)):
            self.replay_buffer.add(
                self._ep.s[i],
                torch.tensor([self._ep.a[i]]).clone().detach(),
                torch.tensor([self._ep.r[i]], dtype=torch.float32).clone().detach(),
                self._ep.s_next[i],
                torch.tensor([self._ep.done[i]]).clone().detach()
            )

        if self.use_her and self.her_k > 0:
            self._apply_her()

        self._ep.clear()

    def _apply_her(self):
        T = len(self._ep)
        for i in range(T):
            future_idxs = np.random.randint(i, T, size=self.her_k)
            for j in future_idxs:
                new_goal = self._ep.ag[j]
                s_relabel = self._replace_goal(self._ep.s[i], new_goal)
                s_next_relabel = self._replace_goal(self._ep.s_next[i], new_goal)
                ag_next = self._ep.ag_next[i]
                r_her = self._adapter.sparse_reward(ag_next, new_goal)
                done_her = bool(r_her >= 1.0)

                self.replay_buffer.add(
                    s_relabel,
                    torch.tensor([self._ep.a[i]]).clone().detach(),
                    torch.tensor([r_her], dtype=torch.float32).clone().detach(),
                    s_next_relabel,
                    torch.tensor([done_her]).clone().detach()
                )

    def _replace_goal(self, s_with_goal, new_goal_xy):
        s = np.array(s_with_goal, dtype=np.float32).copy()
        s[-2:] = new_goal_xy.astype(np.float32)
        return s

    @torch.no_grad()
    def select_action(self, state, deterministic: bool):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).view(1, -1)
        if deterministic or np.random.rand() > self.exp_noise:
            return int(self.q_net(state_t).argmax().item())
        return np.random.randint(0, self.action_dim)

    def train_step(self):
        s, a, r, s_next, dw = self.replay_buffer.sample(self.batch_size)
        with torch.no_grad():
            if self.Double:
                argmax_a = self.q_net(s_next).argmax(dim=1, keepdim=True)
                max_q_next = self.q_target(s_next).gather(1, argmax_a)
            else:
                max_q_next = self.q_target(s_next).max(1)[0].unsqueeze(1)
            target_Q = r + (~dw) * self.gamma * max_q_next

        current_q = self.q_net(s).gather(1, a)
        loss = F.mse_loss(current_q, target_Q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            for p, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        return float(loss.item())

    def save(self, algo, steps, episode, out_dir="./model"):
        os.makedirs(out_dir, exist_ok=True)
        path = f"{out_dir}/{algo}_{episode}_{steps}.pth"
        torch.save(self.q_net.state_dict(), path)
        return path

    def load(self, algo, steps, episode, out_dir="./model"):
        path = f"{out_dir}/{algo}_{episode}_{steps}.pth"
        sd = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(sd)
        self.q_target.load_state_dict(sd)
