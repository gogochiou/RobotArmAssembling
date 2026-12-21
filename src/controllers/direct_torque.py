"""Direct joint-torque pass-through controller (torque actuation mode)."""

from __future__ import annotations

import mujoco
import numpy as np

from controllers.base import ActionCommand, ActuationMode, BaseController
from sim.scene_builder import EFFORT_LIMITS


class DirectTorqueController(BaseController):
    """Torque-mode pass-through applying safety clipping to upper-level 7D torques."""

    actuation_mode: ActuationMode = "torque"

    def __init__(self, tau_limit: np.ndarray | None = None) -> None:
        self._tau_limit = (
            EFFORT_LIMITS.copy()
            if tau_limit is None
            else np.asarray(tau_limit, dtype=np.float64)
        )

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        if cmd.mode != "torque" or cmd.torque is None:
            raise ValueError(
                "DirectTorqueController requires ActionCommand(mode='torque', torque=...), "
                f"got mode={cmd.mode!r}."
            )
        tau = np.asarray(cmd.torque, dtype=np.float64)
        if tau.shape != (7,):
            raise ValueError(f"Expected 7D torque command, got shape {tau.shape}.")
        return np.clip(tau, -self._tau_limit, self._tau_limit)
