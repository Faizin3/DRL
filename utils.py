import numpy as np

SUCCESS_THRESHOLD = 3.0  # sama seperti env kamu

class GoalEnvAdapter:
    """
    Adapter untuk env berbasis goal:
    - extract_state: flatten obs (image, lidar, totalVel, totalDst, totalGeo) -> 1D array
    - achieved_goal_from_info: posisi sekarang dari info
    - desired_goal_from_env: goal dari env
    - concat_goal: state || goal
    - sparse_reward: reward berbasis jarak
    """
    def __init__(self, success_threshold=SUCCESS_THRESHOLD):
        self.success_threshold = success_threshold

    def extract_state(self, obs):
        simg, slidar, tVel, tDst, tGeo = obs
        feats = [
            np.min(slidar), np.max(slidar), np.mean(slidar),
            *tVel, *tDst, *tGeo
        ]
        return np.asarray(feats, dtype=np.float32)

    def achieved_goal_from_info(self, info):
        return np.array([info.get("x_pos", 0.0), info.get("y_pos", 0.0)], dtype=np.float32)

    def desired_goal_from_env(self, env):
        return np.array(env.goal[:2], dtype=np.float32)

    def concat_goal(self, state, goal):
        return np.concatenate([state, goal.astype(np.float32)], axis=0)

    def sparse_reward(self, achieved_goal, desired_goal):
        dist = np.linalg.norm(achieved_goal - desired_goal)
        return 1.0 if dist < self.success_threshold else 0.0


def flatten_obs(obs):
    if isinstance(obs, dict):
        parts = [np.array(v, dtype=np.float32).flatten() for v in obs.values()]
        return np.concatenate(parts)
    elif isinstance(obs, (list, tuple)):
        parts = [np.array(v, dtype=np.float32).flatten() for v in obs]
        return np.concatenate(parts)
    else:
        return np.array(obs, dtype=np.float32).flatten()


def probe_state_dim(env):
    obs = env.reset()
    return flatten_obs(obs).shape[0]


def linear_epsilon(step, eps_start, eps_end, decay_steps):
    if step >= decay_steps:
        return eps_end
    return eps_end + (eps_start - eps_end) * (1.0 - step / float(decay_steps))
