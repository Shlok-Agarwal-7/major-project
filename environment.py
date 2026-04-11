import numpy as np
from typing import Dict, List, Optional, Tuple

from config import EnvConfig


class Obstacle:
    __slots__ = ("center", "radius")

    def __init__(self, cx: float, cy: float, radius: float):
        self.center = np.array([cx, cy], dtype=np.float32)
        self.radius = float(radius)


class PursuitEvasionEnv:
    """Continuous 2D pursuit-evasion environment."""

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
        self._obstacle_radii = [ob.radius for ob in self.obstacles]
        self.ocean_current = np.array(ocean_current, dtype=np.float32)

        self.pursuer_obs_dim = self._compute_pursuer_obs_dim()
        self.target_obs_dim = self._compute_target_obs_dim()
        self.action_dim = 2

        self.pursuer_pos = np.zeros((num_pursuers, 2), dtype=np.float32)
        self.pursuer_vel = np.zeros((num_pursuers, 2), dtype=np.float32)
        self.target_pos = np.zeros((num_targets, 2), dtype=np.float32)
        self.target_vel = np.zeros((num_targets, 2), dtype=np.float32)
        self.active_pursuers = np.ones(num_pursuers, dtype=bool)
        self.active_targets = np.ones(num_targets, dtype=bool)
        self.step_count = 0

        self._prev_pursuer_vel = np.zeros((num_pursuers, 2), dtype=np.float32)
        self._prev_target_vel = np.zeros((num_targets, 2), dtype=np.float32)
        self._pursuer_prev_approached = np.zeros(num_pursuers, dtype=bool)
        self._target_prev_increased_sep = np.zeros(num_targets, dtype=bool)

        self._ocean_rng: Optional[np.random.Generator] = None
        self._ocean_kx = np.array([], dtype=np.float64)
        self._ocean_ky = np.array([], dtype=np.float64)
        self._ocean_amp = np.array([], dtype=np.float64)
        self._ocean_phase = np.array([], dtype=np.float64)
        self._episode_counter = 0

        self._obstacle_drift_vel = np.zeros((0, 2), dtype=np.float64)

    def _compute_pursuer_obs_dim(self) -> int:
        c = self.cfg
        return 2 + 2 + 2 + 2 + c.max_neighbors * 2 + c.max_obstacles_visible * 3 + 2

    def _compute_target_obs_dim(self) -> int:
        c = self.cfg
        return 2 + 2 + c.max_neighbors * 2 + c.max_obstacles_visible * 3 + 2

    def reset(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        self.step_count = 0
        self._episode_counter += 1
        self.active_pursuers = np.ones(self.num_pursuers, dtype=bool)
        self.active_targets = np.ones(self.num_targets, dtype=bool)
        self.pursuer_vel.fill(0.0)
        self.target_vel.fill(0.0)
        self._prev_pursuer_vel.fill(0.0)
        self._prev_target_vel.fill(0.0)
        self._pursuer_prev_approached[:] = False
        self._target_prev_increased_sep[:] = False

        if self._obstacle_radii:
            self.obstacles = self._generate_random_obstacles(self._obstacle_radii)
        else:
            self.obstacles = []
        self._obstacle_drift_vel = np.zeros((len(self.obstacles), 2), dtype=np.float64)

        margin = self.cfg.agent_radius * 2
        hi = self.cfg.world_size - margin
        self.pursuer_pos, self.target_pos = self._place_pursuers_and_targets(margin, hi)
        self._init_random_ocean_state()

        dummy_assignment = {i: i % max(self.num_targets, 1) for i in range(self.num_pursuers)}
        p_obs = [self._get_pursuer_obs(i, dummy_assignment) for i in range(self.num_pursuers)]
        t_obs = [self._get_target_obs(i) for i in range(self.num_targets)]
        return p_obs, t_obs

    def step(
        self,
        pursuer_actions: np.ndarray,
        target_actions: np.ndarray,
        assignment: Dict[int, int],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray, bool, Dict]:
        self.step_count += 1
        self._advance_random_ocean_state()
        c = self.cfg
        dt = float(c.dt)

        pursuer_actions = np.array(pursuer_actions, dtype=np.float32).reshape(self.num_pursuers, 2)
        target_actions = np.array(target_actions, dtype=np.float32).reshape(self.num_targets, 2)
        pursuer_actions = self._clamp_speed(pursuer_actions, c.max_speed_pursuer)
        target_actions = self._clamp_speed(target_actions, c.max_speed_target)

        old_dists: Dict[int, float] = {}
        for i in range(self.num_pursuers):
            if not self.active_pursuers[i]:
                continue
            j = assignment.get(i, -1)
            if j >= 0 and j < self.num_targets and self.active_targets[j]:
                old_dists[i] = self._dist(self.pursuer_pos[i], self.target_pos[j])

        old_target_min_d = np.full(self.num_targets, np.inf, dtype=np.float64)
        for j in range(self.num_targets):
            if not self.active_targets[j]:
                continue
            dmin = np.inf
            for i in range(self.num_pursuers):
                if self.active_pursuers[i]:
                    dmin = min(dmin, self._dist(self.pursuer_pos[i], self.target_pos[j]))
            old_target_min_d[j] = dmin

        n_sub = max(1, int(getattr(c, "num_substeps", 1)))
        sub_dt = dt / n_sub
        bumped_pursuer = np.zeros(self.num_pursuers, dtype=bool)
        bumped_target = np.zeros(self.num_targets, dtype=bool)
        killed_pursuers_this_step: List[int] = []
        captured_this_step: List[int] = []
        obstacle_abort = False

        for _ in range(n_sub):
            ob_prev = np.stack([ob.center.copy() for ob in self.obstacles], axis=0) if self.obstacles else np.zeros((0, 2), dtype=np.float32)
            self._advect_obstacles_with_ocean(sub_dt)

            prev_p = self.pursuer_pos.copy()
            prev_t = self.target_pos.copy()
            for i in range(self.num_pursuers):
                if not self.active_pursuers[i]:
                    continue
                desired_v = pursuer_actions[i] + self._current_at(self.pursuer_pos[i])
                desired_v = self._clamp_speed(desired_v.reshape(1, 2), c.max_speed_pursuer).reshape(2)
                self.pursuer_vel[i] = desired_v
                self.pursuer_pos[i] = self.pursuer_pos[i] + desired_v * sub_dt
            for j in range(self.num_targets):
                if not self.active_targets[j]:
                    continue
                desired_v = target_actions[j] + self._current_at(self.target_pos[j])
                desired_v = self._clamp_speed(desired_v.reshape(1, 2), c.max_speed_target).reshape(2)
                self.target_vel[j] = desired_v
                self.target_pos[j] = self.target_pos[j] + desired_v * sub_dt

            self.pursuer_pos = np.clip(self.pursuer_pos, c.agent_radius, c.world_size - c.agent_radius)
            self.target_pos = np.clip(self.target_pos, c.agent_radius, c.world_size - c.agent_radius)

            for i in range(self.num_pursuers):
                if not self.active_pursuers[i]:
                    continue
                hit, ob_idx = self._touches_any_obstacle(prev_p[i], self.pursuer_pos[i], ob_prev)
                if hit:
                    bumped_pursuer[i] = True
                    self.active_pursuers[i] = False
                    killed_pursuers_this_step.append(i)
                    # Only this hunter is removed; episode continues unless all hunters are gone.
            for j in range(self.num_targets):
                if not self.active_targets[j]:
                    continue
                hit, ob_idx = self._touches_any_obstacle(prev_t[j], self.target_pos[j], ob_prev)
                if hit and ob_idx >= 0:
                    bumped_target[j] = True
                    self._bounce_target_off_obstacle(j, ob_idx)

            capture_thresh = float(c.capture_radius)
            for i in range(self.num_pursuers):
                if not self.active_pursuers[i]:
                    continue
                if i not in assignment:
                    continue
                j = assignment[i]
                if j < 0 or j >= self.num_targets or not self.active_targets[j]:
                    continue
                if self._dist(self.pursuer_pos[i], self.target_pos[j]) < capture_thresh:
                    self.active_targets[j] = False
                    captured_this_step.append(j)

        p_rewards = np.full(self.num_pursuers, -0.01, dtype=np.float32)
        t_rewards = np.full(self.num_targets, 0.01, dtype=np.float32)

        for j in captured_this_step:
            t_rewards[j] -= 100.0
        for i in range(self.num_pursuers):
            if self.active_pursuers[i] and i in assignment and assignment[i] in captured_this_step:
                p_rewards[i] += 100.0

        jitter = float(getattr(c, "jitter_penalty", 0.0))
        if jitter > 0.0:
            for i in range(self.num_pursuers):
                if self.active_pursuers[i] and np.linalg.norm(self._prev_pursuer_vel[i]) > 1e-6 and np.linalg.norm(pursuer_actions[i]) > 1e-6:
                    if float(np.dot(self._prev_pursuer_vel[i], pursuer_actions[i])) < -0.2:
                        p_rewards[i] -= jitter
            for j in range(self.num_targets):
                if self.active_targets[j] and np.linalg.norm(self._prev_target_vel[j]) > 1e-6 and np.linalg.norm(target_actions[j]) > 1e-6:
                    if float(np.dot(self._prev_target_vel[j], target_actions[j])) < -0.2:
                        t_rewards[j] -= jitter

        self._prev_pursuer_vel = pursuer_actions.copy()
        self._prev_target_vel = target_actions.copy()

        d_scale = float(getattr(c, "distance_reward_scale", 3.0))
        t_scale = float(getattr(c, "target_distance_reward_scale", 3.0))
        rev = float(getattr(c, "reversal_distance_penalty_multiplier", 3.0))
        for i in range(self.num_pursuers):
            if not self.active_pursuers[i]:
                self._pursuer_prev_approached[i] = False
                continue
            if i in old_dists and i in assignment and self.active_targets[assignment[i]]:
                nd = self._dist(self.pursuer_pos[i], self.target_pos[assignment[i]])
                delta = old_dists[i] - nd
                p_rewards[i] += delta * d_scale * (rev if (delta < 0 and self._pursuer_prev_approached[i]) else 1.0)
                self._pursuer_prev_approached[i] = delta > 0
        for j in range(self.num_targets):
            if not self.active_targets[j] or not np.isfinite(old_target_min_d[j]):
                self._target_prev_increased_sep[j] = False
                continue
            nd = np.inf
            for i in range(self.num_pursuers):
                if self.active_pursuers[i]:
                    nd = min(nd, self._dist(self.pursuer_pos[i], self.target_pos[j]))
            if np.isfinite(nd):
                imp = nd - old_target_min_d[j]
                t_rewards[j] += imp * t_scale * (rev if (imp < 0 and self._target_prev_increased_sep[j]) else 1.0)
                self._target_prev_increased_sep[j] = imp > 0

        all_targets_inactive = not np.any(self.active_targets)
        all_pursuers_dead = not np.any(self.active_pursuers)
        timeout = self.step_count >= c.max_steps
        done = all_pursuers_dead or timeout or (self.num_targets > 0 and all_targets_inactive)
        all_captured = all_targets_inactive

        ent_bits, ent_max = self._movement_entropy_bits()
        p_obs = [self._get_pursuer_obs(i, assignment) for i in range(self.num_pursuers)]
        t_obs = [self._get_target_obs(j) for j in range(self.num_targets)]
        info = {
            "captured_this_step": captured_this_step,
            "killed_pursuers_this_step": killed_pursuers_this_step,
            "killed_targets_this_step": [],
            "targets_eliminated_obstacle_this_step": [],
            "target_eliminated_by_obstacle": np.zeros(self.num_targets, dtype=bool).tolist(),
            "all_captured": all_captured,
            "all_pursuers_dead": all_pursuers_dead,
            "timeout": timeout,
            "obstacle_abort": obstacle_abort,
            "movement_entropy_bits": ent_bits,
            "movement_entropy_max_bits": ent_max,
            "active_pursuers": self.active_pursuers.copy(),
            "active_targets": self.active_targets.copy(),
        }
        return p_obs, t_obs, p_rewards, t_rewards, done, info

    def _current_at(self, pos: np.ndarray, t_sim: Optional[float] = None) -> np.ndarray:
        c = self.cfg
        mode = str(getattr(c, "ocean_current_model", "constant")).lower()
        base = self.ocean_current * float(getattr(c, "ocean_current_scale", 1.0))
        if t_sim is None:
            t_sim = float(self.step_count * c.dt)
        if mode in ("constant", "uniform"):
            return base.astype(np.float32)
        if mode == "random_waves":
            return self._current_random_waves(pos)
        if mode in ("waves", "wave", "veros"):
            ws = max(float(c.world_size), 1e-6)
            x = float(pos[0]) / ws
            y = float(pos[1]) / ws
            ph = 2.0 * np.pi * float(getattr(c, "wave_current_frequency_hz", 0.035)) * float(t_sim)
            u = float(base[0]) * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * x + ph)
            v = -float(base[1]) * np.sin(2 * np.pi * x + ph) * np.cos(2 * np.pi * y)
            return np.array([u, v], dtype=np.float32)
        return base.astype(np.float32)

    def _init_random_ocean_state(self) -> None:
        if str(getattr(self.cfg, "ocean_current_model", "constant")).lower() != "random_waves":
            self._ocean_amp = np.array([], dtype=np.float64)
            return
        nm = int(getattr(self.cfg, "random_ocean_num_modes", 8))
        seed = getattr(self.cfg, "ocean_rng_seed", None)
        self._ocean_rng = np.random.default_rng() if seed is None else np.random.default_rng(int(seed) + self._episode_counter * 1000003)
        self._ocean_kx = self._ocean_rng.integers(1, 5, size=nm).astype(np.float64)
        self._ocean_ky = self._ocean_rng.integers(1, 5, size=nm).astype(np.float64)
        self._ocean_amp = self._ocean_rng.normal(0.0, 0.4, size=nm).astype(np.float64)
        self._ocean_phase = self._ocean_rng.uniform(0.0, 2.0 * np.pi, size=nm).astype(np.float64)

    def _advance_random_ocean_state(self) -> None:
        if str(getattr(self.cfg, "ocean_current_model", "constant")).lower() != "random_waves" or len(self._ocean_amp) == 0:
            return
        dt = float(self.cfg.dt)
        th = float(getattr(self.cfg, "random_ocean_ou_theta", 0.18))
        sdt = np.sqrt(max(dt, 1e-9))
        sa = float(getattr(self.cfg, "random_ocean_amp_noise", 0.06))
        sp = float(getattr(self.cfg, "random_ocean_phase_noise", 0.07))
        self._ocean_amp += -th * self._ocean_amp * dt + self._ocean_rng.normal(0.0, sa * sdt, len(self._ocean_amp))
        self._ocean_phase += self._ocean_rng.normal(0.0, sp * sdt, len(self._ocean_phase))

    def _current_random_waves(self, pos: np.ndarray) -> np.ndarray:
        if len(self._ocean_amp) == 0:
            return np.zeros(2, dtype=np.float32)
        ws = max(float(self.cfg.world_size), 1e-6)
        x = float(pos[0]) / ws
        y = float(pos[1]) / ws
        twopi = 2.0 * np.pi
        dpsidx = 0.0
        dpsidy = 0.0
        for i in range(len(self._ocean_amp)):
            ang = twopi * (self._ocean_kx[i] * x + self._ocean_ky[i] * y) + self._ocean_phase[i]
            co = np.cos(ang)
            dpsidx += self._ocean_amp[i] * co * twopi * self._ocean_kx[i] / ws
            dpsidy += self._ocean_amp[i] * co * twopi * self._ocean_ky[i] / ws
        vec = np.array([dpsidy, -dpsidx], dtype=np.float64)
        m = float(np.linalg.norm(vec))
        cap = float(getattr(self.cfg, "random_ocean_grad_cap", 1.2))
        if m > cap and m > 1e-9:
            vec *= cap / m
        base = self.ocean_current * float(getattr(self.cfg, "ocean_current_scale", 1.0))
        strength = float(np.linalg.norm(base)) + 1e-8
        vec *= strength * float(getattr(self.cfg, "random_ocean_strength_scale", 0.42))
        return (vec + base.astype(np.float64)).astype(np.float32)

    def _advect_obstacles_with_ocean(self, sub_dt: float) -> None:
        """Move obstacle centers with the local ocean velocity (same field as agents)."""
        if not self.obstacles or sub_dt <= 0.0 or not bool(getattr(self.cfg, "obstacle_float_enabled", True)):
            return
        c = self.cfg
        ws = float(c.world_size)
        extra = float(getattr(c, "obstacle_lethal_extra", 0.0))
        min_sep = float(getattr(c, "obstacle_min_separation", 0.1))
        coupling = float(getattr(c, "obstacle_current_coupling", 1.0)) * float(getattr(c, "obstacle_drift_speed_scale", 1.0))
        smooth = float(np.clip(getattr(c, "obstacle_drift_smoothing", 0.42), 1e-6, 1.0))
        vmax = float(getattr(c, "obstacle_max_speed", 2.2))
        if self._obstacle_drift_vel.shape != (len(self.obstacles), 2):
            self._obstacle_drift_vel = np.zeros((len(self.obstacles), 2), dtype=np.float64)
        old = [ob.center.copy() for ob in self.obstacles]
        proposed: List[np.ndarray] = []
        for i, ob in enumerate(self.obstacles):
            v_des = self._current_at(ob.center).astype(np.float64) * coupling
            spd = float(np.linalg.norm(v_des))
            if spd > vmax and spd > 1e-9:
                v_des *= vmax / spd
            self._obstacle_drift_vel[i] = (1.0 - smooth) * self._obstacle_drift_vel[i] + smooth * v_des
            nxt = ob.center.astype(np.float64) + self._obstacle_drift_vel[i] * sub_dt
            keep = float(ob.radius) + extra
            nxt[0] = np.clip(nxt[0], keep, ws - keep)
            nxt[1] = np.clip(nxt[1], keep, ws - keep)
            proposed.append(nxt.astype(np.float32))
        for i, ob in enumerate(self.obstacles):
            ok = True
            for j in range(i):
                if self._dist(proposed[i], self.obstacles[j].center) < float(ob.radius) + float(self.obstacles[j].radius) + min_sep:
                    ok = False
                    break
            ob.center = proposed[i] if ok else old[i]

    def _touches_any_obstacle(self, p0: np.ndarray, p1: np.ndarray, ob_prev: np.ndarray) -> Tuple[bool, int]:
        ns = max(2, int(getattr(self.cfg, "obstacle_swept_samples", 7)))
        eps = float(getattr(self.cfg, "obstacle_touch_epsilon", 1e-5))
        for k, ob in enumerate(self.obstacles):
            th = float(ob.radius) + float(self.cfg.agent_radius) + float(getattr(self.cfg, "obstacle_lethal_extra", 0.0)) + eps
            o0 = ob_prev[k] if len(ob_prev) > 0 else ob.center
            o1 = ob.center
            for si in range(ns):
                u = si / max(ns - 1, 1)
                oc = o0 * (1.0 - u) + o1 * u
                if self._segment_point_distance(p0, p1, oc) <= th:
                    return True, k
        return False, -1

    def _bounce_target_off_obstacle(self, j: int, ob_idx: int) -> None:
        ob = self.obstacles[ob_idx]
        p = self.target_pos[j].astype(np.float64)
        o = ob.center.astype(np.float64)
        d = p - o
        dist = float(np.linalg.norm(d))
        eps = 1e-8
        th = float(ob.radius) + float(self.cfg.agent_radius) + float(getattr(self.cfg, "obstacle_lethal_extra", 0.0))
        sep = float(getattr(self.cfg, "target_obstacle_bounce_separate", 0.04))
        n = d / (dist + eps) if dist > eps else np.array([1.0, 0.0], dtype=np.float64)
        self.target_pos[j] = (o + n * (th + sep)).astype(np.float32)
        v = self.target_vel[j].astype(np.float64)
        vn = float(np.dot(v, n))
        if vn < 0.0:
            r = float(getattr(self.cfg, "target_obstacle_bounce_restitution", 0.82))
            v = v - (1.0 + r) * vn * n
        spd = float(np.linalg.norm(v))
        vmax = float(self.cfg.max_speed_target)
        if spd > vmax and spd > 1e-9:
            v *= vmax / spd
        self.target_vel[j] = v.astype(np.float32)

    @staticmethod
    def _segment_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
        ab = b - a
        den = float(np.dot(ab, ab))
        if den <= 1e-12:
            return float(np.linalg.norm(p - a))
        t = float(np.dot(p - a, ab) / den)
        t = max(0.0, min(1.0, t))
        q = a + t * ab
        return float(np.linalg.norm(p - q))

    def _movement_entropy_bits(self) -> Tuple[float, float]:
        bins = int(getattr(self.cfg, "movement_entropy_bins", 8))
        vels: List[np.ndarray] = []
        for i in range(self.num_pursuers):
            if self.active_pursuers[i]:
                vels.append(self.pursuer_vel[i])
        for j in range(self.num_targets):
            if self.active_targets[j]:
                vels.append(self.target_vel[j])
        if len(vels) < 2:
            return 0.0, float(np.log2(max(bins, 2)))
        ang = np.arctan2(np.stack(vels)[:, 1], np.stack(vels)[:, 0])
        hist, _ = np.histogram(ang, bins=np.linspace(-np.pi, np.pi, bins + 1))
        p = hist[hist > 0].astype(np.float64)
        p /= max(float(p.sum()), 1e-9)
        return float(-np.sum(p * np.log2(p))), float(np.log2(bins))

    def sample_current_field(self, grid_n: int = 24, t_sim: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ws = float(self.cfg.world_size)
        xs = np.linspace(0.0, ws, grid_n, dtype=np.float64)
        ys = np.linspace(0.0, ws, grid_n, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys)
        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        for iy in range(grid_n):
            for ix in range(grid_n):
                v = self._current_at(np.array([X[iy, ix], Y[iy, ix]], dtype=np.float32), t_sim=t_sim)
                U[iy, ix], V[iy, ix] = float(v[0]), float(v[1])
        return X, Y, U, V

    def _get_pursuer_obs(self, idx: int, assignment: Dict[int, int]) -> np.ndarray:
        c = self.cfg
        if not self.active_pursuers[idx]:
            return np.zeros(self.pursuer_obs_dim, dtype=np.float32)
        ws = c.world_size
        obs: List[np.ndarray] = [self.pursuer_pos[idx] / ws, self.pursuer_vel[idx] / max(c.max_speed_pursuer, 1e-6)]
        if idx in assignment and assignment[idx] < self.num_targets and self.active_targets[assignment[idx]]:
            t = self.target_pos[assignment[idx]]
            d = t - self.pursuer_pos[idx]
            n = np.linalg.norm(d) + 1e-8
            obs += [t / ws, (d / n).astype(np.float32)]
        else:
            obs += [np.zeros(2, np.float32), np.zeros(2, np.float32)]
        neigh = np.zeros(c.max_neighbors * 2, dtype=np.float32)
        dists = [(self._dist(self.pursuer_pos[idx], self.pursuer_pos[k]), k) for k in range(self.num_pursuers) if k != idx and self.active_pursuers[k]]
        dists.sort()
        for ni, (_, k) in enumerate(dists[: c.max_neighbors]):
            neigh[2 * ni : 2 * ni + 2] = (self.pursuer_pos[k] - self.pursuer_pos[idx]) / ws
        obs.append(neigh)
        ob = np.zeros(c.max_obstacles_visible * 3, dtype=np.float32)
        od = [(self._dist(self.pursuer_pos[idx], o.center), o) for o in self.obstacles]
        od.sort(key=lambda x: x[0])
        danger = (c.agent_radius + float(getattr(c, "obstacle_lethal_extra", 0.0))) / ws + 1e-8
        for oi, (_, o) in enumerate(od[: c.max_obstacles_visible]):
            ob[3 * oi : 3 * oi + 2] = (o.center - self.pursuer_pos[idx]) / ws
            ob[3 * oi + 2] = float(o.radius) / ws + danger
        obs.append(ob)
        obs.append(self._current_at(self.pursuer_pos[idx]) / max(c.max_speed_pursuer, 1e-6))
        return np.concatenate(obs).astype(np.float32)

    def _get_target_obs(self, idx: int) -> np.ndarray:
        c = self.cfg
        if not self.active_targets[idx]:
            return np.zeros(self.target_obs_dim, dtype=np.float32)
        ws = c.world_size
        obs: List[np.ndarray] = [self.target_pos[idx] / ws, self.target_vel[idx] / max(c.max_speed_target, 1e-6)]
        dists = [(self._dist(self.target_pos[idx], self.pursuer_pos[k]), k) for k in range(self.num_pursuers) if self.active_pursuers[k]]
        dists.sort()
        neigh = np.zeros(c.max_neighbors * 2, dtype=np.float32)
        for ni, (_, k) in enumerate(dists[: c.max_neighbors]):
            neigh[2 * ni : 2 * ni + 2] = (self.pursuer_pos[k] - self.target_pos[idx]) / ws
        obs.append(neigh)
        ob = np.zeros(c.max_obstacles_visible * 3, dtype=np.float32)
        od = [(self._dist(self.target_pos[idx], o.center), o) for o in self.obstacles]
        od.sort(key=lambda x: x[0])
        danger = (c.agent_radius + float(getattr(c, "obstacle_lethal_extra", 0.0))) / ws + 1e-8
        for oi, (_, o) in enumerate(od[: c.max_obstacles_visible]):
            ob[3 * oi : 3 * oi + 2] = (o.center - self.target_pos[idx]) / ws
            ob[3 * oi + 2] = float(o.radius) / ws + danger
        obs.append(ob)
        obs.append(self._current_at(self.target_pos[idx]) / max(c.max_speed_target, 1e-6))
        return np.concatenate(obs).astype(np.float32)

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _obstacle_kill_threshold(self, ob: Obstacle) -> float:
        return float(ob.radius) + float(self.cfg.agent_radius) + float(getattr(self.cfg, "obstacle_lethal_extra", 0.0))

    def _spawn_blocked_by_obstacle(self, pos: np.ndarray) -> bool:
        clr = float(getattr(self.cfg, "spawn_obstacle_clearance", 0.03))
        return any(self._dist(pos, ob.center) <= self._obstacle_kill_threshold(ob) + clr for ob in self.obstacles)

    def _spawn_blocked_by_agents(self, pos: np.ndarray, placed: np.ndarray, n_placed: int) -> bool:
        if n_placed <= 0:
            return False
        need = 2.0 * float(self.cfg.agent_radius) + float(getattr(self.cfg, "spawn_agent_clearance", 0.08))
        for i in range(n_placed):
            if self._dist(pos, placed[i]) < need:
                return True
        return False

    def _sample_spawn(self, lo: float, hi: float, placed: np.ndarray, n_placed: int) -> np.ndarray:
        for _ in range(2500):
            p = np.random.uniform(lo, hi, size=2).astype(np.float32)
            if self._spawn_blocked_by_obstacle(p) or self._spawn_blocked_by_agents(p, placed, n_placed):
                continue
            return p
        step = float(getattr(self.cfg, "spawn_grid_step", 0.18))
        xs = np.arange(lo, hi + 1e-9, step)
        ys = np.arange(lo, hi + 1e-9, step)
        cands = [(x, y) for x in xs for y in ys]
        np.random.shuffle(cands)
        for x, y in cands:
            p = np.array([x, y], dtype=np.float32)
            if not self._spawn_blocked_by_obstacle(p) and not self._spawn_blocked_by_agents(p, placed, n_placed):
                return p
        raise RuntimeError("No legal spawn found.")

    def _place_pursuers_and_targets(self, lo: float, hi: float) -> Tuple[np.ndarray, np.ndarray]:
        n = self.num_pursuers + self.num_targets
        if n == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        placed = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            placed[i] = self._sample_spawn(lo, hi, placed, i)
        return placed[: self.num_pursuers].copy(), placed[self.num_pursuers :].copy()

    def _generate_random_obstacles(self, radii: List[float]) -> List[Obstacle]:
        out: List[Obstacle] = []
        ws = float(self.cfg.world_size)
        margin = float(self.cfg.agent_radius) * 2.0
        min_sep = float(getattr(self.cfg, "obstacle_min_separation", 0.1))
        extra = float(getattr(self.cfg, "obstacle_lethal_extra", 0.0))
        for r in radii:
            lo = float(r) + extra + margin
            hi = ws - float(r) - extra - margin
            for _ in range(500):
                cx, cy = np.random.uniform(lo, hi, size=2).astype(np.float32)
                p = np.array([cx, cy], dtype=np.float32)
                if all(self._dist(p, o.center) >= float(r) + float(o.radius) + min_sep for o in out):
                    out.append(Obstacle(cx, cy, float(r)))
                    break
        return out

    @staticmethod
    def _clamp_speed(actions: np.ndarray, max_speed: float) -> np.ndarray:
        speeds = np.linalg.norm(actions, axis=-1, keepdims=True)
        scales = np.where(speeds > max_speed, max_speed / (speeds + 1e-8), 1.0)
        return actions * scales
