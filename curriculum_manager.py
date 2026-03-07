from collections import deque
from typing import List, Optional

from config import CurriculumStage, TrainingConfig


class CurriculumManager:
    """
    Manages a sequence of curriculum stages that progressively increase
    environment difficulty. Advancement is triggered when the pursuer
    capture rate exceeds a threshold over a rolling window.
    """

    def __init__(self, stages: List[CurriculumStage], threshold: float = 0.7, window: int = 100):
        assert len(stages) > 0, "At least one curriculum stage is required"
        self.stages = stages
        self.threshold = threshold
        self.window = window
        self.current_idx = 0
        self.capture_history: deque = deque(maxlen=window)

    @classmethod
    def from_config(cls, cfg: TrainingConfig) -> "CurriculumManager":
        return cls(
            stages=cfg.curriculum_stages,
            threshold=cfg.advancement_threshold,
            window=cfg.advancement_window,
        )

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.current_idx]

    @property
    def is_final_stage(self) -> bool:
        return self.current_idx >= len(self.stages) - 1

    def record_episode(self, all_captured: bool):
        self.capture_history.append(1.0 if all_captured else 0.0)

    def should_advance(self) -> bool:
        if self.is_final_stage:
            return False
        if len(self.capture_history) < self.window:
            return False
        rate = sum(self.capture_history) / len(self.capture_history)
        return rate >= self.threshold

    def advance(self) -> Optional[CurriculumStage]:
        """Advance to the next stage. Returns new stage or None if already final."""
        if self.is_final_stage:
            return None
        self.current_idx += 1
        self.capture_history.clear()
        return self.current_stage

    @property
    def capture_rate(self) -> float:
        if len(self.capture_history) == 0:
            return 0.0
        return sum(self.capture_history) / len(self.capture_history)

    def state_dict(self) -> dict:
        return {
            "current_idx": self.current_idx,
            "capture_history": list(self.capture_history),
        }

    def load_state_dict(self, state: dict):
        self.current_idx = state["current_idx"]
        self.capture_history = deque(state["capture_history"], maxlen=self.window)
