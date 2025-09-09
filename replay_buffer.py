import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, state_dim, device, max_size=int(1e6)):
        self.max_size = max_size
        self.device = device
        self.ptr = 0
        self.size = 0

        self.s = torch.zeros((max_size, state_dim), dtype=torch.float, device="cpu")
        self.a = torch.zeros((max_size, 1), dtype=torch.long, device="cpu")
        self.r = torch.zeros((max_size, 1), dtype=torch.float, device="cpu")
        self.s_next = torch.zeros((max_size, state_dim), dtype=torch.float, device="cpu")
        self.dw = torch.zeros((max_size, 1), dtype=torch.bool, device="cpu")

    def add(self, s, a, r, s_next, dw):
        self.s[self.ptr] = torch.from_numpy(s).float()
        self.a[self.ptr] = torch.tensor(a).long()
        self.r[self.ptr] = torch.tensor(r).float()
        self.s_next[self.ptr] = torch.from_numpy(s_next).float()
        self.dw[self.ptr] = torch.tensor(dw).bool()

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = torch.randint(0, self.size, (batch_size,))
        return (
            self.s[ind].to(self.device),
            self.a[ind].to(self.device),
            self.r[ind].to(self.device),
            self.s_next[ind].to(self.device),
            self.dw[ind].to(self.device),
        )


class EpisodeBuffer:
    def __init__(self):
        self.clear()

    def add(self, s, a, r, s_next, done, ag, dg, ag_next):
        self.s.append(s)
        self.a.append(int(a))
        self.r.append(float(r))
        self.s_next.append(s_next)
        self.done.append(bool(done))
        self.ag.append(ag)       # achieved goal
        self.dg.append(dg)       # desired goal
        self.ag_next.append(ag_next)

    def __len__(self):
        return len(self.s)

    def clear(self):
        self.s, self.a, self.r, self.s_next, self.done = [], [], [], [], []
        self.ag, self.dg, self.ag_next = [], [], []


class HERReplayBuffer(ReplayBuffer):
    def __init__(self, state_dim, device, goal_dim, max_size=int(1e6), k=4):
        super().__init__(state_dim, device, max_size)
        self.k = k
        self.goal_dim = goal_dim  # panjang vektor goal

    def _replace_goal(self, state, new_goal):
        """Asumsi state = [obs, goal] → ganti goal di bagian terakhir"""
        s_new = np.copy(state)
        s_new[-self.goal_dim:] = new_goal
        return s_new

    def add_episode(self, episode: EpisodeBuffer):
        for i in range(len(episode)):
            # pengalaman asli
            self.add(episode.s[i], episode.a[i], episode.r[i], episode.s_next[i], episode.done[i])

            # generate k hindsight goal tambahan
            for _ in range(self.k):
                future_idx = np.random.randint(i, len(episode))
                new_goal = episode.ag_next[future_idx]

                # ganti goal di state dan next state
                s_her = self._replace_goal(episode.s[i], new_goal)
                s_next_her = self._replace_goal(episode.s_next[i], new_goal)

                # reward baru
                r_ = 1.0 if np.allclose(episode.ag_next[i], new_goal) else 0.0

                self.add(s_her, episode.a[i], r_, s_next_her, episode.done[i])
