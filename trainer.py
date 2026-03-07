import json
import os
import sys
import time
import numpy as np
import torch
from typing import Dict, List, Optional

from config import Config, CurriculumStage
from environment import PursuitEvasionEnv, Obstacle
from auction import compute_assignment
from matd3_agent import MATD3Agent
from target_agent import TargetTD3Agent
from replay_buffer import ReplayBuffer
from curriculum_manager import CurriculumManager


class TrainingHistory:
    """Accumulates per-episode metrics for analysis and visualization."""

    def __init__(self):
        self.episodes: List[int] = []
        self.steps: List[int] = []
        self.captured: List[bool] = []
        self.pursuer_reward: List[float] = []
        self.target_reward: List[float] = []
        self.capture_rate: List[float] = []
        self.stage: List[int] = []
        self.stage_transitions: List[int] = []
        self.wall_time: List[float] = []
        self._start_time = time.time()

    def record(self, episode: int, steps: int, all_captured: bool,
               p_reward: float, t_reward: float, capture_rate: float,
               stage_idx: int):
        self.episodes.append(episode)
        self.steps.append(steps)
        self.captured.append(all_captured)
        self.pursuer_reward.append(p_reward)
        self.target_reward.append(t_reward)
        self.capture_rate.append(capture_rate)
        self.stage.append(stage_idx)
        self.wall_time.append(time.time() - self._start_time)

    def record_stage_transition(self, episode: int):
        self.stage_transitions.append(episode)

    @property
    def best_capture_rate(self) -> float:
        return max(self.capture_rate) if self.capture_rate else 0.0

    @property
    def best_capture_rate_episode(self) -> int:
        if not self.capture_rate:
            return 0
        idx = int(np.argmax(self.capture_rate))
        return self.episodes[idx]

    def save(self, path: str):
        def _to_native(lst):
            """Convert numpy scalars to Python builtins for JSON."""
            return [x.item() if hasattr(x, "item") else x for x in lst]

        data = {
            "episodes": _to_native(self.episodes),
            "steps": _to_native(self.steps),
            "captured": [bool(x) for x in self.captured],
            "pursuer_reward": _to_native(self.pursuer_reward),
            "target_reward": _to_native(self.target_reward),
            "capture_rate": _to_native(self.capture_rate),
            "stage": _to_native(self.stage),
            "stage_transitions": _to_native(self.stage_transitions),
            "wall_time": _to_native(self.wall_time),
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "TrainingHistory":
        with open(path, "r") as f:
            data = json.load(f)
        h = cls()
        h.episodes = data["episodes"]
        h.steps = data["steps"]
        h.captured = data["captured"]
        h.pursuer_reward = data["pursuer_reward"]
        h.target_reward = data["target_reward"]
        h.capture_rate = data["capture_rate"]
        h.stage = data["stage"]
        h.stage_transitions = data["stage_transitions"]
        h.wall_time = data["wall_time"]
        return h


class Trainer:
    """
    Orchestrates the full training loop: curriculum management, adversarial
    training phases, episode execution, and checkpointing.
    """

    def __init__(self, config: Config):
        self.cfg = config
        self.device = config.training.device
        self.curriculum = CurriculumManager.from_config(config.training)
        self.history = TrainingHistory()

        self.env: Optional[PursuitEvasionEnv] = None
        self.pursuer_agent: Optional[MATD3Agent] = None
        self.target_agent: Optional[TargetTD3Agent] = None
        self.pursuer_buffer: Optional[ReplayBuffer] = None

        self.global_step = 0
        self.episode_count = 0

        self._init_stage(self.curriculum.current_stage)

    # ------------------------------------------------------------------
    # Stage initialization
    # ------------------------------------------------------------------

    def _init_stage(self, stage: CurriculumStage):
        """Full initialization -- used only once at the start of training."""
        self._rebuild_env(stage)

        obs_dim_p = self.env.pursuer_obs_dim
        obs_dim_t = self.env.target_obs_dim
        act_dim = self.env.action_dim
        n_p = stage.num_pursuers

        self.pursuer_agent = MATD3Agent(
            obs_dim=obs_dim_p,
            action_dim=act_dim,
            num_agents=n_p,
            config=self.cfg.matd3,
            device=self.device,
        )

        self.target_agent = TargetTD3Agent(
            obs_dim=obs_dim_t,
            action_dim=act_dim,
            config=self.cfg.target,
            device=self.device,
        )

        joint_obs_dim = obs_dim_p * n_p
        joint_act_dim = act_dim * n_p
        self.pursuer_buffer = ReplayBuffer(
            max_size=self.cfg.matd3.buffer_size,
            joint_obs_dim=joint_obs_dim,
            joint_action_dim=joint_act_dim,
            num_agents=n_p,
            obs_dim=obs_dim_p,
        )

    def _advance_stage(self, stage: CurriculumStage):
        """
        Advance to a new curriculum stage while preserving all learned
        networks and the replay buffer. Only the environment is rebuilt.

        This works because the number of pursuers is fixed across stages,
        so observation dims, action dims, and joint dims never change.
        """
        self._rebuild_env(stage)

    def _rebuild_env(self, stage: CurriculumStage):
        obstacles = [
            Obstacle(cx, cy, r) for cx, cy, r in stage.obstacle_configs
        ]
        self.env = PursuitEvasionEnv(
            num_pursuers=stage.num_pursuers,
            num_targets=stage.num_targets,
            obstacles=obstacles,
            ocean_current=stage.ocean_current,
            config=self.cfg.env,
        )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, total_episodes: Optional[int] = None):
        total_episodes = total_episodes or self.cfg.training.total_episodes
        ep_start = time.time()

        for ep in range(1, total_episodes + 1):
            self.episode_count = ep

            metrics = self._run_episode()

            # curriculum tracking
            self.curriculum.record_episode(metrics["all_captured"])
            cr = self.curriculum.capture_rate

            # record full history
            self.history.record(
                episode=ep,
                steps=metrics["steps"],
                all_captured=metrics["all_captured"],
                p_reward=metrics["pursuer_total_reward"],
                t_reward=metrics["target_total_reward"],
                capture_rate=cr,
                stage_idx=self.curriculum.current_idx + 1,
            )

            if self.curriculum.should_advance():
                new_stage = self.curriculum.advance()
                if new_stage is not None:
                    self.history.record_stage_transition(ep)
                    print()
                    print(
                        f"[Curriculum] Advancing to stage {self.curriculum.current_idx + 1}: "
                        f"{new_stage.num_pursuers}P vs {new_stage.num_targets}T, "
                        f"{new_stage.num_obstacles} obstacles, current={new_stage.ocean_current} "
                        f"(networks preserved)"
                    )
                    self._advance_stage(new_stage)

            # --- per-episode progress line (printed every episode) ---
            elapsed = time.time() - ep_start
            eps_per_sec = ep / max(elapsed, 1e-6)
            eta = (total_episodes - ep) / max(eps_per_sec, 1e-6)
            captured_str = "YES" if metrics["all_captured"] else " no"
            bar_len = 30
            filled = int(bar_len * ep / total_episodes)
            bar = "=" * filled + ">" + "." * (bar_len - filled - 1)

            line = (
                f"[{bar}] Ep {ep}/{total_episodes} | "
                f"S{self.curriculum.current_idx + 1} | "
                f"cap={captured_str} rate={cr:.0%} best={self.history.best_capture_rate:.0%} | "
                f"steps={metrics['steps']:3d} "
                f"p_r={metrics['pursuer_total_reward']:+7.2f} "
                f"t_r={metrics['target_total_reward']:+6.2f} | "
                f"{eps_per_sec:.1f} ep/s ETA {eta:.0f}s\n"
            )
            sys.stdout.write(line)
            sys.stdout.flush()

            if ep % self.cfg.training.checkpoint_interval == 0:
                self.save_checkpoint(f"checkpoint_ep{ep}.pt")

        print()  # final newline after progress bar

        # save training log
        os.makedirs("checkpoints", exist_ok=True)
        self.history.save(os.path.join("checkpoints", "training_log.json"))

    # ------------------------------------------------------------------
    # Single episode
    # ------------------------------------------------------------------

    def _run_episode(self) -> Dict:
        env = self.env
        p_obs_list, t_obs_list = env.reset()

        total_p_reward = 0.0
        total_t_reward = 0.0
        steps = 0
        done = False

        while not done:
            steps += 1
            self.global_step += 1

            # auction assignment
            assignment = compute_assignment(
                env.pursuer_pos, env.target_pos, env.active_targets
            )

            # refresh observations with current assignment
            p_obs_list = [env._get_pursuer_obs(i, assignment) for i in range(env.num_pursuers)]

            # actions (both sides always explore during training)
            p_actions = self.pursuer_agent.select_actions(p_obs_list, explore=True)
            t_actions = self.target_agent.select_actions(t_obs_list, explore=True)

            # scale actions to actual speed
            p_actions_env = p_actions * self.cfg.env.max_speed_pursuer
            t_actions_env = t_actions * self.cfg.env.max_speed_target

            # step
            next_p_obs, next_t_obs, p_rewards, t_rewards, done, info = env.step(
                p_actions_env, t_actions_env, assignment
            )

            total_p_reward += p_rewards.sum()
            total_t_reward += t_rewards.sum()

            # store pursuer transitions
            n_p = env.num_pursuers
            per_obs = np.stack(p_obs_list)
            joint_obs = per_obs.flatten()
            joint_actions = p_actions.flatten()
            next_per_obs = np.stack(next_p_obs)
            next_joint_obs = next_per_obs.flatten()

            self.pursuer_buffer.add(
                per_obs=per_obs,
                joint_obs=joint_obs,
                joint_actions=joint_actions,
                rewards=p_rewards,
                next_per_obs=next_per_obs,
                next_joint_obs=next_joint_obs,
                done=float(done),
            )

            # store target transitions (per-target)
            for j in range(env.num_targets):
                self.target_agent.store_transition(
                    obs=t_obs_list[j],
                    action=t_actions[j],
                    reward=t_rewards[j],
                    next_obs=next_t_obs[j],
                    done=float(done),
                )

            # training updates -- pursuers always, targets after warmup
            if self.global_step > self.cfg.training.warmup_steps:
                self.pursuer_agent.update(
                    self.pursuer_buffer, self.cfg.matd3.batch_size
                )
                if self.episode_count > self.cfg.training.target_warmup_episodes:
                    self.target_agent.update(self.cfg.target.batch_size)

            p_obs_list = next_p_obs
            t_obs_list = next_t_obs

        return {
            "steps": steps,
            "all_captured": info["all_captured"],
            "pursuer_total_reward": total_p_reward,
            "target_total_reward": total_t_reward,
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, filename: str = "checkpoint.pt"):
        os.makedirs("checkpoints", exist_ok=True)
        path = os.path.join("checkpoints", filename)
        state = {
            "pursuer_agent": self.pursuer_agent.state_dict(),
            "target_agent": self.target_agent.state_dict(),
            "curriculum": self.curriculum.state_dict(),
            "global_step": self.global_step,
            "episode_count": self.episode_count,
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.curriculum.load_state_dict(state["curriculum"])
        self._init_stage(self.curriculum.current_stage)
        self.pursuer_agent.load_state_dict(state["pursuer_agent"])
        self.target_agent.load_state_dict(state["target_agent"])
        self.global_step = state["global_step"]
        self.episode_count = state["episode_count"]
