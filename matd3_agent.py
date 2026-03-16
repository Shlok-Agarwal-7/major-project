import copy
import numpy as np
import torch
import torch.nn.functional as F
from typing import List

from networks import Actor, Critic
from config import MATD3Config


class MATD3Agent:
    """
    Multi-Agent Twin Delayed DDPG (MATD3) for pursuers.

    Uses a shared actor (parameter sharing across all pursuers) and
    twin centralized critics that take joiznt observations and joint actions
    (CTDE paradigm).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        config: MATD3Config,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.cfg = config
        self.device = device
        self.update_step = 0

        joint_obs_dim = obs_dim * num_agents
        joint_act_dim = action_dim * num_agents
        critic_input_dim = joint_obs_dim + joint_act_dim

        # shared actor (all pursuers use the same network)
        self.actor = Actor(obs_dim, action_dim, config.hidden_dim, max_action=1.0).to(device)
        self.actor_target = copy.deepcopy(self.actor)

        # twin centralized critics
        self.critic1 = Critic(critic_input_dim, config.hidden_dim).to(device)
        self.critic2 = Critic(critic_input_dim, config.hidden_dim).to(device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=config.critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=config.critic_lr)

        # Action smoothing to reduce oscillation (EMA of actions over time)
        self._prev_actions = np.zeros((num_agents, action_dim), dtype=np.float32)
        self._action_smoothing = 0.55  # blend: 0.55 * prev + 0.45 * new

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        """Select action for a single pursuer given its observation."""
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action = self.actor(obs_t).cpu().numpy().flatten()

        if explore:
            noise = np.random.normal(0, self.cfg.exploration_noise, size=action.shape)
            action = action + noise

        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def select_actions(self, observations: List[np.ndarray], explore: bool = True) -> np.ndarray:
        """Select actions for all pursuers, with smoothing to reduce oscillation."""
        actions = np.array([self.select_action(obs, explore) for obs in observations])
        # Exponential moving average to smooth actions and reduce jitter
        alpha = self._action_smoothing
        actions = (alpha * self._prev_actions + (1.0 - alpha) * actions).astype(np.float32)
        actions = np.clip(actions, -1.0, 1.0)
        self._prev_actions = actions.copy()
        return actions

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, replay_buffer, batch_size: int) -> dict:
        """Perform one update step on critics (and delayed actor update)."""
        if replay_buffer.size < batch_size:
            return {}

        self.update_step += 1

        (per_obs, joint_obs, joint_actions, rewards,
         next_per_obs, next_joint_obs, dones) = replay_buffer.sample(batch_size, self.device)

        # --- target actions with smoothing ---
        # next_per_obs shape: (batch, num_agents, obs_dim)
        batch = next_per_obs.shape[0]
        next_per_flat = next_per_obs.reshape(batch * self.num_agents, self.obs_dim)
        with torch.no_grad():
            next_actions_flat = self.actor_target(next_per_flat)
            # target policy smoothing: add clipped noise
            noise = (torch.randn_like(next_actions_flat) * self.cfg.target_noise).clamp(
                -self.cfg.noise_clip, self.cfg.noise_clip
            )
            next_actions_flat = (next_actions_flat + noise).clamp(-1.0, 1.0)

        next_joint_actions = next_actions_flat.reshape(batch, self.num_agents * self.action_dim)

        # --- critic targets ---
        with torch.no_grad():
            q1_next = self.critic1_target(next_joint_obs, next_joint_actions)
            q2_next = self.critic2_target(next_joint_obs, next_joint_actions)
            q_next = torch.min(q1_next, q2_next)
            # use mean reward across agents as the team reward for critics
            team_reward = rewards.mean(dim=1, keepdim=True)
            target_q = team_reward + self.cfg.gamma * (1.0 - dones) * q_next

        # --- update critics ---
        q1 = self.critic1(joint_obs, joint_actions)
        q2 = self.critic2(joint_obs, joint_actions)
        critic1_loss = F.mse_loss(q1, target_q)
        critic2_loss = F.mse_loss(q2, target_q)

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), max_norm=0.5)
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), max_norm=0.5)
        self.critic2_optimizer.step()

        metrics = {"critic1_loss": critic1_loss.item(), "critic2_loss": critic2_loss.item()}

        # --- delayed actor update ---
        if self.update_step % self.cfg.policy_delay == 0:
            per_flat = per_obs.reshape(batch * self.num_agents, self.obs_dim)
            current_actions_flat = self.actor(per_flat)
            current_joint_actions = current_actions_flat.reshape(batch, self.num_agents * self.action_dim)

            actor_loss = -self.critic1(joint_obs, current_joint_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            self.actor_optimizer.step()

            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

            metrics["actor_loss"] = actor_loss.item()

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
