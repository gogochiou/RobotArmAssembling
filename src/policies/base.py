"""Abstract base class for pluggable 50 Hz upper-level policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from controllers.base import ActionCommand
from envs.base_arm_env import Observation


class BasePolicy(ABC):
    """Unified interface for all trajectory, classical force-control, and RL policies."""

    def reset(self, obs: Observation) -> None:
        """Reset internal policy state at the start of an episode."""

    @abstractmethod
    def act(self, obs: Observation) -> ActionCommand:
        """Compute the next 50 Hz :class:`ActionCommand` from the current observation."""
