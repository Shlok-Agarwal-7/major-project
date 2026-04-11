from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class EnvConfig:
    world_size: float = 7.0
    """Margin used for border-camping detection (distance from world edges)."""
    target_boundary_margin: float = 0.6
    dt: float = 0.1
    max_steps: int = 200
    agent_radius: float = 0.25
    # Two disks (radius r) touch at 2r; small slack helps RL stability.
    capture_radius: float = 0.58
    max_speed_pursuer: float = 1.5
    max_speed_target: float = 0.55
    max_neighbors: int = 3
    max_obstacles_visible: int = 3
    # Sub-steps per env step so movement is resolved incrementally; prevents passing through obstacles.
    num_substeps: int = 5
    obstacle_collision_penalty: float = 0.0
    jitter_penalty: float = 0.0
    distance_reward_scale: float = 3.0
    target_distance_reward_scale: float = 3.0
    reversal_distance_penalty_multiplier: float = 3.0
    ocean_current_scale: float = 0.12
    ocean_current_model: str = "random_waves"
    wave_current_frequency_hz: float = 0.035
    random_ocean_num_modes: int = 8
    random_ocean_ou_theta: float = 0.18
    random_ocean_amp_noise: float = 0.06
    random_ocean_phase_noise: float = 0.07
    random_ocean_grad_cap: float = 1.2
    random_ocean_strength_scale: float = 0.42
    # When mean ocean_current is ~0, eddy strength still scales from this floor so water (and floating obstacles) moves.
    random_ocean_strength_floor: float = 0.12
    ocean_rng_seed: Optional[int] = None
    movement_entropy_bins: int = 8
    obstacle_lethal_extra: float = 0.04
    obstacle_min_separation: float = 0.1
    obstacle_float_enabled: bool = True
    # Match local water velocity u_water(x); 1.0 = same advection as agents' current term.
    obstacle_current_coupling: float = 1.0
    obstacle_drift_speed_scale: float = 1.0
    obstacle_drift_smoothing: float = 0.55
    obstacle_max_speed: float = 1.6
    obstacle_swept_samples: int = 7
    obstacle_touch_epsilon: float = 1e-5
    spawn_obstacle_clearance: float = 0.03
    spawn_agent_clearance: float = 0.08
    spawn_grid_step: float = 0.18
    target_obstacle_bounce_restitution: float = 0.82
    target_obstacle_bounce_separate: float = 0.04


@dataclass
class MATD3Config:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    exploration_noise: float = 0.1
    target_noise: float = 0.2
    noise_clip: float = 0.5
    hidden_dim: int = 256
    batch_size: int = 512
    buffer_size: int = 1_000_000


@dataclass
class TargetConfig:
    actor_lr: float = 5e-5
    critic_lr: float = 5e-5
    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    exploration_noise: float = 0.05
    target_noise: float = 0.2
    noise_clip: float = 0.5
    hidden_dim: int = 256
    batch_size: int = 256
    buffer_size: int = 500_000


@dataclass
class CurriculumStage:
    num_pursuers: int
    num_targets: int
    num_obstacles: int
    ocean_current: Tuple[float, float]
    obstacle_configs: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class TrainingConfig:
    total_episodes: int = 50_000
    warmup_steps: int = 1000
    eval_interval: int = 200
    checkpoint_interval: int = 500
    advancement_threshold: float = 0.7
    advancement_window: int = 100
    target_warmup_episodes: int = 300
    seed: int = 42
    device: str = "cpu"

    curriculum_stages: List[CurriculumStage] = field(default_factory=lambda: [
        CurriculumStage(
            num_pursuers=3, num_targets=3, num_obstacles=0,
            ocean_current=(0.0, 0.0),
        ),
        CurriculumStage(
            num_pursuers=3, num_targets=3, num_obstacles=3,
            ocean_current=(0.018, 0.008),
            obstacle_configs=[(2.5, 2.5, 0.3), (3.8, 1.2, 0.25), (1.0, 3.5, 0.25)],
        ),
    ])


def stage_obstacle_radii(stage: CurriculumStage, default_radius: float = 0.28) -> List[float]:
    radii = [float(t[2]) for t in stage.obstacle_configs]
    n = int(stage.num_obstacles)
    while len(radii) < n:
        radii.append(default_radius)
    return radii[:n]


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    matd3: MATD3Config = field(default_factory=MATD3Config)
    target: TargetConfig = field(default_factory=TargetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
