"""Direct joint-position pass-through controller (position actuation mode)."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from controllers.base import ActionCommand, ActuationMode, BaseController
from controllers.math_utils import get_arm_indices
from sim.scene_builder import ARM_JOINT_NAMES


@dataclass
class JointPositionConfig:
    """Configuration for :class:`JointPositionController`."""

    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    joint_margin: float = 0.02  # [rad] safety margin inside hard limits


class JointPositionController(BaseController):
    """Position-mode pass-through writing clipped ``q_des`` to MuJoCo position servos."""

    actuation_mode: ActuationMode = "position"

    def __init__(self, cfg: JointPositionConfig | None = None) -> None:
        self.cfg = cfg or JointPositionConfig()
        self._q_min: np.ndarray | None = None
        self._q_max: np.ndarray | None = None

    def _ensure_initialized(self, model: mujoco.MjModel) -> None:
        if self._q_min is None:
            _, _, q_min, q_max = get_arm_indices(model, self.cfg.joint_names)
            self._q_min = q_min + self.cfg.joint_margin
            self._q_max = q_max - self.cfg.joint_margin

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._q_min = None
        self._ensure_initialized(model)

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        if cmd.mode != "joint_pos" or cmd.joint_pos is None:
            raise ValueError(
                "JointPositionController requires ActionCommand(mode='joint_pos', joint_pos=...), "
                f"got mode={cmd.mode!r}."
            )
        self._ensure_initialized(model)
        assert self._q_min is not None and self._q_max is not None
        return np.clip(np.asarray(cmd.joint_pos, dtype=np.float64), self._q_min, self._q_max)
