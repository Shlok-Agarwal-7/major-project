import numpy as np
from typing import Dict, List, Optional, Tuple

from config import EnvConfig


class Obstacle:
    __slots__ = ("center", "radius")

    def __init__(self, cx: float, cy: float, radius: float):
        self.center = np.array([cx, cy], dtype=np.float32)
        self.radius = radius


class PursuitEvasionEnv:
    """Continuous 2D pursuit-evasion environment (Gymnasium-style interface)."""

    def __init__(
        self,
        num_pursuers: int,
        num_targets: int,
        obstacles: Optional[List[Obstacle]] = None,
        ocean_current: Tuple[float, float] = (0.0, 0.0),
        config: Optional[EnvConfig] = None,
    ):
        self.cfg = config or EnvConfig()
        self.num_pursuers = num_pursuers
        self.num_targets = num_targets
        self.obstacles: List[Obstacle] = obstacles or []
        self.ocean_current = np.array(ocean_current, dtype=np.float32)

        self.pursuer_obs_dim = self._compute_pursuer_obs_dim()
        self.target_obs_dim = self._compute_target_obs_dim()
        self.action_dim = 2

        # state arrays (initialized on reset)
        self.pursuer_pos: np.ndarray = np.zeros((num_pursuers, 2), dtype=np.float32)
        self.pursuer_vel: np.ndarray = np.zeros((num_pursuers, 2), dtype=np.float32)
        self.target_pos: np.ndarray = np.zeros((num_targets, 2), dtype=np.float32)
        self.target_vel: np.ndarray = np.zeros((num_targets, 2), dtype=np.float32)
        self.active_targets: np.ndarray = np.ones(num_targets, dtype=bool)
        self.step_count: int = 0

    # ------------------------------------------------------------------
    # Observation dimension helpers
    # ------------------------------------------------------------------

    def _compute_pursuer_obs_dim(self) -> int:
        # own pos(2) + vel(2) + assigned target pos(2) + direction to target(2)
        # + nearby agents relative pos (max_neighbors * 2)
        # + nearby obstacles (max_obstacles_visible * 3: rel_x, rel_y, radius)
        # + ocean current(2)
        c = self.cfg
        return 2 + 2 + 2 + 2 + c.max_neighbors * 2 + c.max_obstacles_visible * 3 + 2

    def _compute_target_obs_dim(self) -> int:
        c = self.cfg
        # own pos(2) + vel(2) + nearest pursuers (max_neighbors * 2)
        # + nearby obstacles (max_obstacles_visible * 3) + current(2)
        return 2 + 2 + c.max_neighbors * 2 + c.max_obstacles_visible * 3 + 2

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Reset the environment. Returns (pursuer_observations, target_observations)."""
        self.step_count = 0
        self.active_targets = np.ones(self.num_targets, dtype=bool)
        self.pursuer_vel = np.zeros((self.num_pursuers, 2), dtype=np.float32)
        self.target_vel = np.zeros((self.num_targets, 2), dtype=np.float32)

        margin = self.cfg.agent_radius * 2
        hi = self.cfg.world_size - margin

        self.pursuer_pos = self._place_agents(self.num_pursuers, margin, hi)
        self.target_pos = self._place_agents(self.num_targets, margin, hi)

        dummy_assignment = {i: i % self.num_targets for i in range(self.num_pursuers)}
        p_obs = [self._get_pursuer_obs(i, dummy_assignment) for i in range(self.num_pursuers)]
        t_obs = [self._get_target_obs(i) for i in range(self.num_targets)]
        return p_obs, t_obs

    def _place_agents(self, n: int, lo: float, hi: float) -> np.ndarray:
        """Place agents randomly, avoiding overlap with obstacles."""
        positions = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            for _ in range(200):
                pos = np.random.uniform(lo, hi, size=2).astype(np.float32)
                if not self._collides_with_obstacle(pos):
                    positions[i] = pos
                    break
        return positions

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self,
        pursuer_actions: np.ndarray,
        target_actions: np.ndarray,
        assignment: Dict[int, int],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray, bool, Dict]:
        """
        Execute one timestep.

        Returns:
            pursuer_obs, target_obs, pursuer_rewards, target_rewards, done, info
        """
        self.step_count += 1
        dt = self.cfg.dt

        pursuer_actions = np.array(pursuer_actions, dtype=np.float32).reshape(self.num_pursuers, 2)
        target_actions = np.array(target_actions, dtype=np.float32).reshape(self.num_targets, 2)

        # clamp actions
        pursuer_actions = self._clamp_speed(pursuer_actions, self.cfg.max_speed_pursuer)
        target_actions = self._clamp_speed(target_actions, self.cfg.max_speed_target)

        # snapshot distances before movement for delta shaping
        old_dists: Dict[int, float] = {}
        for i in range(self.num_pursuers):
            j = assignment.get(i, -1)
            if j >= 0 and self.active_targets[j]:
                old_dists[i] = self._dist(self.pursuer_pos[i], self.target_pos[j])

        # apply dynamics  (action + ocean_current) * dt
        self.pursuer_vel = pursuer_actions.copy()
        self.target_vel = target_actions.copy()

        self.pursuer_pos += (pursuer_actions + self.ocean_current) * dt
        for j in range(self.num_targets):
            if self.active_targets[j]:
                self.target_pos[j] += (target_actions[j] + self.ocean_current) * dt

        # clamp to world bounds
        self.pursuer_pos = np.clip(self.pursuer_pos, 0.0, self.cfg.world_size)
        self.target_pos = np.clip(self.target_pos, 0.0, self.cfg.world_size)

        # --- compute rewards ---
        p_rewards = np.full(self.num_pursuers, -0.01, dtype=np.float32)
        t_rewards = np.full(self.num_targets, 0.01, dtype=np.float32)

        # capture check
        captured_this_step: List[int] = []
        for i in range(self.num_pursuers):
            if i not in assignment:
                continue
            j = assignment[i]
            if not self.active_targets[j]:
                continue
            if self._dist(self.pursuer_pos[i], self.target_pos[j]) < self.cfg.capture_radius:
                p_rewards[i] += 100.0
                t_rewards[j] -= 100.0
                self.active_targets[j] = False
                captured_this_step.append(j)

        # obstacle collisions
        for i in range(self.num_pursuers):
            if self._collides_with_obstacle(self.pursuer_pos[i]):
                p_rewards[i] -= 2.0
        for j in range(self.num_targets):
            if self.active_targets[j] and self._collides_with_obstacle(self.target_pos[j]):
                t_rewards[j] -= 2.0

        # agent-agent collisions (pursuer-pursuer)
        for i in range(self.num_pursuers):
            for k in range(i + 1, self.num_pursuers):
                if self._dist(self.pursuer_pos[i], self.pursuer_pos[k]) < 2 * self.cfg.agent_radius:
                    p_rewards[i] -= 0.1
                    p_rewards[k] -= 0.1

        # delta-distance shaping: reward closing the gap to assigned target
        for i in range(self.num_pursuers):
            if i in old_dists and i in assignment and self.active_targets[assignment[i]]:
                new_dist = self._dist(self.pursuer_pos[i], self.target_pos[assignment[i]])
                delta = old_dists[i] - new_dist
                p_rewards[i] += delta * 3.0

        # termination
        all_captured = not np.any(self.active_targets)
        timeout = self.step_count >= self.cfg.max_steps
        done = all_captured or timeout

        p_obs = [self._get_pursuer_obs(i, assignment) for i in range(self.num_pursuers)]
        t_obs = [self._get_target_obs(j) for j in range(self.num_targets)]

        info = {
            "captured_this_step": captured_this_step,
            "all_captured": all_captured,
            "timeout": timeout,
            "active_targets": self.active_targets.copy(),
        }

        return p_obs, t_obs, p_rewards, t_rewards, done, info

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_pursuer_obs(self, idx: int, assignment: Dict[int, int]) -> np.ndarray:
        c = self.cfg
        ws = c.world_size
        obs_parts: List[np.ndarray] = []

        # own position & velocity (normalized to [0,1])
        obs_parts.append(self.pursuer_pos[idx] / ws)
        obs_parts.append(self.pursuer_vel[idx] / c.max_speed_pursuer)

        # assigned target position + unit direction to target
        if idx in assignment and self.active_targets[assignment[idx]]:
            target_pos = self.target_pos[assignment[idx]]
            obs_parts.append(target_pos / ws)
            diff = target_pos - self.pursuer_pos[idx]
            dist = np.linalg.norm(diff) + 1e-8
            obs_parts.append((diff / dist).astype(np.float32))
        else:
            obs_parts.append(np.zeros(2, dtype=np.float32))
            obs_parts.append(np.zeros(2, dtype=np.float32))

        # nearby agents (relative positions of K nearest pursuers)
        dists = []
        for k in range(self.num_pursuers):
            if k == idx:
                continue
            dists.append((self._dist(self.pursuer_pos[idx], self.pursuer_pos[k]), k))
        dists.sort()
        neighbor_obs = np.zeros(c.max_neighbors * 2, dtype=np.float32)
        for n_i, (_, k) in enumerate(dists[: c.max_neighbors]):
            rel = (self.pursuer_pos[k] - self.pursuer_pos[idx]) / ws
            neighbor_obs[n_i * 2: n_i * 2 + 2] = rel
        obs_parts.append(neighbor_obs)

        # nearby obstacles
        obs_obs = np.zeros(c.max_obstacles_visible * 3, dtype=np.float32)
        ob_dists = [
            (self._dist(self.pursuer_pos[idx], ob.center), ob) for ob in self.obstacles
        ]
        ob_dists.sort()
        for o_i, (_, ob) in enumerate(ob_dists[: c.max_obstacles_visible]):
            rel = (ob.center - self.pursuer_pos[idx]) / ws
            obs_obs[o_i * 3: o_i * 3 + 2] = rel
            obs_obs[o_i * 3 + 2] = ob.radius / ws
        obs_parts.append(obs_obs)

        # ocean current
        obs_parts.append(self.ocean_current / c.max_speed_pursuer)

        return np.concatenate(obs_parts).astype(np.float32)

    def _get_target_obs(self, idx: int) -> np.ndarray:
        c = self.cfg
        ws = c.world_size
        obs_parts: List[np.ndarray] = []

        obs_parts.append(self.target_pos[idx] / ws)
        obs_parts.append(self.target_vel[idx] / c.max_speed_target)

        # nearest pursuers
        dists = [
            (self._dist(self.target_pos[idx], self.pursuer_pos[k]), k)
            for k in range(self.num_pursuers)
        ]
        dists.sort()
        neighbor_obs = np.zeros(c.max_neighbors * 2, dtype=np.float32)
        for n_i, (_, k) in enumerate(dists[: c.max_neighbors]):
            rel = (self.pursuer_pos[k] - self.target_pos[idx]) / ws
            neighbor_obs[n_i * 2: n_i * 2 + 2] = rel
        obs_parts.append(neighbor_obs)

        # obstacles
        obs_obs = np.zeros(c.max_obstacles_visible * 3, dtype=np.float32)
        ob_dists = [
            (self._dist(self.target_pos[idx], ob.center), ob) for ob in self.obstacles
        ]
        ob_dists.sort()
        for o_i, (_, ob) in enumerate(ob_dists[: c.max_obstacles_visible]):
            rel = (ob.center - self.target_pos[idx]) / ws
            obs_obs[o_i * 3: o_i * 3 + 2] = rel
            obs_obs[o_i * 3 + 2] = ob.radius / ws
        obs_parts.append(obs_obs)

        obs_parts.append(self.ocean_current / c.max_speed_target)

        return np.concatenate(obs_parts).astype(np.float32)

    # ------------------------------------------------------------------
    # Collision helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _collides_with_obstacle(self, pos: np.ndarray) -> bool:
        for ob in self.obstacles:
            if self._dist(pos, ob.center) < ob.radius + self.cfg.agent_radius:
                return True
        return False

    @staticmethod
    def _clamp_speed(actions: np.ndarray, max_speed: float) -> np.ndarray:
        speeds = np.linalg.norm(actions, axis=-1, keepdims=True)
        scales = np.where(speeds > max_speed, max_speed / (speeds + 1e-8), 1.0)
        return actions * scales
