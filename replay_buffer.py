import numpy as np
import torch
from typing import Tuple


class ReplayBuffer:
    """Fixed-size replay buffer storing joint transitions for multi-agent training."""

    def __init__(self, max_size: int, joint_obs_dim: int, joint_action_dim: int, num_agents: int, obs_dim: int):
        self.max_size = max_size
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.ptr = 0
        self.size = 0

        self.joint_obs = np.zeros((max_size, joint_obs_dim), dtype=np.float32)
        self.joint_actions = np.zeros((max_size, joint_action_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, num_agents), dtype=np.float32)
        self.next_joint_obs = np.zeros((max_size, joint_obs_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
        # per-agent observations (for actor updates)
        self.per_agent_obs = np.zeros((max_size, num_agents, obs_dim), dtype=np.float32)
        self.next_per_agent_obs = np.zeros((max_size, num_agents, obs_dim), dtype=np.float32)

    def add(
        self,
        per_obs: np.ndarray,
        joint_obs: np.ndarray,
        joint_actions: np.ndarray,
        rewards: np.ndarray,
        next_per_obs: np.ndarray,
        next_joint_obs: np.ndarray,
        done: float,
    ):
        idx = self.ptr
        self.per_agent_obs[idx] = per_obs
        self.joint_obs[idx] = joint_obs
        self.joint_actions[idx] = joint_actions
        self.rewards[idx] = rewards
        self.next_per_agent_obs[idx] = next_per_obs
        self.next_joint_obs[idx] = next_joint_obs
        self.dones[idx] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, device: str = "cpu") -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.per_agent_obs[indices], device=device),
            torch.tensor(self.joint_obs[indices], device=device),
            torch.tensor(self.joint_actions[indices], device=device),
            torch.tensor(self.rewards[indices], device=device),
            torch.tensor(self.next_per_agent_obs[indices], device=device),
            torch.tensor(self.next_joint_obs[indices], device=device),
            torch.tensor(self.dones[indices], device=device),
        )

    def clear(self):
        self.ptr = 0
        self.size = 0
