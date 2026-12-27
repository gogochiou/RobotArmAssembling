"""Core controller interfaces and unified ActionCommand contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from sim.scene_builder import ActuationMode

ActionMode = Literal["pose", "delta_pose", "wrench", "joint_pos", "torque"]


@dataclass
class ActionCommand:
    """Unified command sent from an upper-level Policy (50 Hz) to a Controller (500 Hz).

    All quaternions use MuJoCo's ``(w, x, y, z)`` convention.
    """

    mode: ActionMode
    pos: np.ndarray | None = None  # (3,) target TCP position [m]
    quat: np.ndarray | None = None  # (4,) target TCP orientation (w, x, y, z)
    delta_pos: np.ndarray | None = None  # (3,) incremental TCP translation [m]
    delta_rotvec: np.ndarray | None = None  # (3,) incremental TCP rotation vector [rad]
    vel: np.ndarray | None = None  # (6,) feedforward TCP twist [vx,vy,vz,wx,wy,wz]
    wrench: np.ndarray | None = None  # (6,) desired/feedforward TCP wrench [N, N*m]
    stiffness: np.ndarray | None = None  # (6,) diagonal stiffness [kx,ky,kz,krx,kry,krz]
    joint_pos: np.ndarray | None = None  # (7,) target joint positions [rad]
    joint_vel: np.ndarray | None = None  # (7,) feedforward joint velocities [rad/s]
    torque: np.ndarray | None = None  # (7,) direct joint torques [N*m]
    task_quat: np.ndarray | None = None  # (4,) task-frame quat (w, x, y, z) for stiffness/lock/leash
    compliance_offset_local: np.ndarray | None = None  # (3,) TCP-local compliance center offset [m]


class BaseController(ABC):
    """Abstract base class for low-level 500 Hz MuJoCo arm controllers.

    Each concrete controller declares its required ``actuation_mode`` so that
    environments can automatically build (or validate) matching MuJoCo actuators.
    """

    actuation_mode: ActuationMode

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Reset internal controller state (e.g., integrated reference pose) at episode start."""

    def on_policy_step(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> None:
        """Optional hook invoked once per policy step (50 Hz) before the 500 Hz substeps."""

    @abstractmethod
    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        """Compute the 7D control vector written to ``data.ctrl[:7]`` at 500 Hz."""
