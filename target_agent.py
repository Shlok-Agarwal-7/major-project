import copy
import numpy as np
import torch
import torch.nn.functional as F
from typing import List

from networks import Actor, Critic
from replay_buffer import ReplayBuffer
from config import TargetConfig


class TargetTD3Agent:
    """
    Single-agent TD3 for adversarial target agents.

    Each target shares the same policy (parameter sharing). The target agent
    has its own replay buffer storing single-agent transitions.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: TargetConfig,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = config
        self.device = device
        self.update_step = 0

        critic_input_dim = obs_dim + action_dim

        self.actor = Actor(obs_dim, action_dim, config.hidden_dim, max_action=1.0).to(device)
        self.actor_target = copy.deepcopy(self.actor)

        self.critic1 = Critic(critic_input_dim, config.hidden_dim).to(device)
        self.critic2 = Critic(critic_input_dim, config.hidden_dim).to(device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=config.critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=config.critic_lr)

        # own replay buffer for target transitions
        self.buffer = ReplayBuffer(
            max_size=config.buffer_size,
            joint_obs_dim=obs_dim,
            joint_action_dim=action_dim,
            num_agents=1,
            obs_dim=obs_dim,
        )
        # Action smoothing to reduce oscillation
        self._prev_actions = None  # list of (num_targets, action_dim), set on first call
        self._action_smoothing = 0.55

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action = self.actor(obs_t).cpu().numpy().flatten()

        if explore:
            noise = np.random.normal(0, self.cfg.exploration_noise, size=action.shape)
            action = action + noise

        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def select_actions(self, observations: List[np.ndarray], explore: bool = True) -> np.ndarray:
        actions = np.array([self.select_action(obs, explore) for obs in observations])
        n = len(actions)
        if self._prev_actions is None or len(self._prev_actions) != n:
            self._prev_actions = np.zeros((n, self.action_dim), dtype=np.float32)
        alpha = self._action_smoothing
        actions = (alpha * self._prev_actions + (1.0 - alpha) * actions).astype(np.float32)
        actions = np.clip(actions, -1.0, 1.0)
        self._prev_actions = actions.copy()
        return actions

    # ------------------------------------------------------------------
    # Buffer interaction
    # ------------------------------------------------------------------

    def store_transition(self, obs: np.ndarray, action: np.ndarray, reward: float,
                         next_obs: np.ndarray, done: float):
        self.buffer.add(
            per_obs=obs.reshape(1, -1),
            joint_obs=obs,
            joint_actions=action,
            rewards=np.array([reward], dtype=np.float32),
            next_per_obs=next_obs.reshape(1, -1),
            next_joint_obs=next_obs,
            done=done,
        )

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, batch_size: int) -> dict:
        if self.buffer.size < batch_size:
            return {}

        self.update_step += 1

        (_, obs_batch, actions_batch, rewards_batch,
         _, next_obs_batch, dones_batch) = self.buffer.sample(batch_size, self.device)

        rewards_batch = rewards_batch[:, 0:1]  # shape (batch, 1)

        with torch.no_grad():
            next_actions = self.actor_target(next_obs_batch)
            noise = (torch.randn_like(next_actions) * self.cfg.target_noise).clamp(
                -self.cfg.noise_clip, self.cfg.noise_clip
            )
            next_actions = (next_actions + noise).clamp(-1.0, 1.0)

            q1_next = self.critic1_target(next_obs_batch, next_actions)
            q2_next = self.critic2_target(next_obs_batch, next_actions)
            target_q = rewards_batch + self.cfg.gamma * (1.0 - dones_batch) * torch.min(q1_next, q2_next)

        q1 = self.critic1(obs_batch, actions_batch)
        q2 = self.critic2(obs_batch, actions_batch)
        c1_loss = F.mse_loss(q1, target_q)
        c2_loss = F.mse_loss(q2, target_q)

        self.critic1_optimizer.zero_grad()
        c1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), max_norm=0.5)
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        c2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), max_norm=0.5)
        self.critic2_optimizer.step()

        metrics = {"target_critic1_loss": c1_loss.item(), "target_critic2_loss": c2_loss.item()}

        if self.update_step % self.cfg.policy_delay == 0:
            actor_loss = -self.critic1(obs_batch, self.actor(obs_batch)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            self.actor_optimizer.step()

            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

            metrics["target_actor_loss"] = actor_loss.item()

        return metrics

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _soft_update(self, source: torch.nn.Module, target: torch.nn.Module):
        for sp, tp in zip(source.parameters(), target.parameters()):
            tp.data.copy_(self.cfg.tau * sp.data + (1.0 - self.cfg.tau) * tp.data)

    def freeze(self):
        for p in self.actor.parameters():
            p.requires_grad = False
        for p in self.critic1.parameters():
            p.requires_grad = False
        for p in self.critic2.parameters():
            p.requires_grad = False

    def unfreeze(self):
        for p in self.actor.parameters():
            p.requires_grad = True
        for p in self.critic1.parameters():
            p.requires_grad = True
        for p in self.critic2.parameters():
            p.requires_grad = True

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "update_step": self.update_step,
        }

    def load_state_dict(self, state: dict):
        self.actor.load_state_dict(state["actor"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic1.load_state_dict(state["critic1"])
        self.critic2.load_state_dict(state["critic2"])
        self.critic1_target.load_state_dict(state["critic1_target"])
        self.critic2_target.load_state_dict(state["critic2_target"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic1_optimizer.load_state_dict(state["critic1_optimizer"])
        self.critic2_optimizer.load_state_dict(state["critic2_optimizer"])
        self.update_step = state["update_step"]
