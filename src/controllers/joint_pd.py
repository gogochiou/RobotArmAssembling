"""Software joint-space PD controller (torque actuation mode)."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from controllers.base import ActionCommand, ActuationMode, BaseController
from controllers.math_utils import get_arm_indices
from sim.scene_builder import ARM_JOINT_NAMES, EFFORT_LIMITS

DEFAULT_KP = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0)
DEFAULT_KD = (50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0)


@dataclass
class JointPDConfig:
    """Configuration for :class:`JointPDController`."""

    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    kp: tuple[float, ...] = DEFAULT_KP
    kd: tuple[float, ...] = DEFAULT_KD
    max_err: float = 0.25  # [rad] per-joint error leash to prevent torque spikes
    joint_margin: float = 0.02  # [rad] soft margin from hard limits
    tau_limit: np.ndarray | None = None


class JointPDController(BaseController):
    """Torque-mode joint PD controller with soft limits, error leash, and torque clipping.

    Relies on MuJoCo ``gravcomp=1`` on robot bodies for gravity compensation.
    """

    actuation_mode: ActuationMode = "torque"

    def __init__(self, cfg: JointPDConfig | None = None) -> None:
        self.cfg = cfg or JointPDConfig()
        self._kp = np.asarray(self.cfg.kp, dtype=np.float64)
        self._kd = np.asarray(self.cfg.kd, dtype=np.float64)
        self._tau_limit = (
            EFFORT_LIMITS.copy()
            if self.cfg.tau_limit is None
            else np.asarray(self.cfg.tau_limit, dtype=np.float64)
        )
        self._qpos_ids: np.ndarray | None = None
        self._dof_ids: np.ndarray | None = None
        self._q_min: np.ndarray | None = None
        self._q_max: np.ndarray | None = None

    def _ensure_initialized(self, model: mujoco.MjModel) -> None:
        if self._qpos_ids is None:
            self._qpos_ids, self._dof_ids, q_min, q_max = get_arm_indices(
                model, self.cfg.joint_names
            )
            self._q_min = q_min + self.cfg.joint_margin
            self._q_max = q_max - self.cfg.joint_margin

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._qpos_ids = None
        self._ensure_initialized(model)

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        if cmd.mode != "joint_pos" or cmd.joint_pos is None:
            raise ValueError(
                f"JointPDController requires ActionCommand(mode='joint_pos', joint_pos=...), "
                f"got mode={cmd.mode!r}."
            )
        self._ensure_initialized(model)
        assert (
            self._qpos_ids is not None
            and self._dof_ids is not None
            and self._q_min is not None
            and self._q_max is not None
        )

        q = data.qpos[self._qpos_ids]
        dq = data.qvel[self._dof_ids]
        q_des = np.clip(np.asarray(cmd.joint_pos, dtype=np.float64), self._q_min, self._q_max)
        dq_des = (
            np.zeros_like(dq)
            if cmd.joint_vel is None
            else np.asarray(cmd.joint_vel, dtype=np.float64)
        )

        err = q_des - q
        if self.cfg.max_err > 0.0:
            err = np.clip(err, -self.cfg.max_err, self.cfg.max_err)

        tau = self._kp * err + self._kd * (dq_des - dq)
        return np.clip(tau, -self._tau_limit, self._tau_limit)
