from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class EnvConfig:
    world_size: float = 7.0
    """Margin used for border-camping detection (distance from world edges)."""
    target_boundary_margin: float = 0.6
    dt: float = 0.1
    max_steps: int = 200
    agent_radius: float = 0.25
    capture_radius: float = 0.3
    max_speed_pursuer: float = 1.5
    max_speed_target: float = 0.6
    max_neighbors: int = 3
    max_obstacles_visible: int = 3
    # Sub-steps per env step so movement is resolved incrementally; prevents passing through obstacles.
    num_substeps: int = 5
    # Severe penalty when an agent hits an obstacle (bump).
    obstacle_collision_penalty: float = 10.0
    # Penalty when velocity direction flips (oscillation/jitter).
    jitter_penalty: float = 0.25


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
            ocean_current=(0.05, 0.02),
            obstacle_configs=[(2.5, 2.5, 0.3), (3.8, 1.2, 0.25), (1.0, 3.5, 0.25)],
        ),
    ])


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    matd3: MATD3Config = field(default_factory=MATD3Config)
    target: TargetConfig = field(default_factory=TargetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
