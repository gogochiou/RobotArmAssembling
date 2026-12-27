"""Phase 1 reusable Franka Panda arm environment (collision-free tracking).

Automatically matches MuJoCo's actuation mode (``torque`` vs. ``position``) to
the supplied :class:`BaseController`, preventing actuator/command mismatches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from controllers.base import ActionCommand, BaseController
from controllers.task_impedance import TaskSpaceImpedanceController
from sim.scene_builder import (
    HOME_QPOS,
    TARGET_MOCAP_BODY,
    PandaSceneConfig,
    build_panda_model,
)
from sim.sensors import SensorNoiseConfig, SensorSuite


@dataclass
class Observation:
    """Unified no-vision observation shared across Phase 1 and Phase 2+ environments."""

    q: np.ndarray  # (7,) joint positions [rad]
    dq: np.ndarray  # (7,) joint velocities [rad/s]
    tau_measured: np.ndarray  # (7,) actual actuator joint torques [N*m]
    tcp_pos: np.ndarray  # (3,) TCP world position [m]
    tcp_quat: np.ndarray  # (4,) TCP world orientation (w, x, y, z)
    tcp_vel: np.ndarray  # (6,) TCP world twist [vx, vy, vz, wx, wy, wz]
    wrench_ft: np.ndarray  # (6,) wrist 6D F/T sensor [fx, fy, fz, tx, ty, tz]
    wrench_jac: np.ndarray  # (6,) Jacobian-estimated external wrench [N, N*m]
    nominal_hole_pos: np.ndarray | None = None  # (3,) nominal docking target (Phase 2+)
    nominal_hole_quat: np.ndarray | None = None  # (4,) nominal docking orientation
    last_action: ActionCommand | None = None
    time: float = 0.0


class BaseArmEnv:
    """Collision-free Franka Panda environment for trajectory & controller testing.

    Runs 50 Hz policy steps (default ``decimation=10``) over 500 Hz physics
    (``dt=0.002 s``), executing ``controller.compute_ctrl()`` at every substep.
    """

    def __init__(
        self,
        controller: BaseController | None = None,
        scene_cfg: PandaSceneConfig | None = None,
        noise_cfg: SensorNoiseConfig | None = None,
        decimation: int = 10,
        seed: int = 0,
    ) -> None:
        self.controller: BaseController = controller or TaskSpaceImpedanceController()

        if scene_cfg is None:
            scene_cfg = PandaSceneConfig(actuation_mode=self.controller.actuation_mode)
        elif scene_cfg.actuation_mode != self.controller.actuation_mode:
            raise ValueError(
                f"Actuation mode mismatch: controller {type(self.controller).__name__} requires "
                f"actuation_mode={self.controller.actuation_mode!r}, but scene_cfg specifies "
                f"actuation_mode={scene_cfg.actuation_mode!r}."
            )

        self.scene_cfg = scene_cfg
        self.decimation = int(decimation)
        self.rng = np.random.default_rng(seed)

        self.model, self.data = build_panda_model(self.scene_cfg)
        self.sensors = SensorSuite(self.model, noise_cfg=noise_cfg)
        self._last_action: ActionCommand | None = None
        self._step_count = 0

        mocap_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, TARGET_MOCAP_BODY
        )
        self._target_mocap_id: int | None = (
            int(self.model.body_mocapid[mocap_body_id]) if mocap_body_id >= 0 else None
        )

    @property
    def dt(self) -> float:
        """Policy step duration [s] (``timestep * decimation``)."""
        return float(self.model.opt.timestep) * self.decimation

    @property
    def physics_dt(self) -> float:
        return float(self.model.opt.timestep)

    def set_target_marker(
        self, pos: np.ndarray | None = None, quat: np.ndarray | None = None
    ) -> None:
        """Move the visual-only mocap target frame in the MuJoCo viewer."""
        if self._target_mocap_id is None:
            return
        if pos is not None:
            self.data.mocap_pos[self._target_mocap_id] = np.asarray(pos, dtype=np.float64)
        if quat is not None:
            self.data.mocap_quat[self._target_mocap_id] = np.asarray(quat, dtype=np.float64)

    def reset(self, qpos: np.ndarray | None = None, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        default_q0 = (
            HOME_QPOS
            if self.scene_cfg.initial_qpos is None
            else np.asarray(self.scene_cfg.initial_qpos, dtype=np.float64)
        )
        q0 = default_q0 if qpos is None else np.asarray(qpos, dtype=np.float64)
        self.data.qpos[:7] = q0
        self.data.qvel[:] = 0.0
        if self.scene_cfg.actuation_mode == "position":
            self.data.ctrl[:7] = q0
        else:
            self.data.ctrl[:7] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.sensors.reset(self.rng)
        self.controller.reset(self.model, self.data)
        self._last_action = None
        self._step_count = 0

        obs = self._build_observation()
        self.set_target_marker(obs.tcp_pos, obs.tcp_quat)
        return obs

    def step(self, cmd: ActionCommand) -> tuple[Observation, dict[str, Any]]:
        """Execute one 50 Hz policy step (``decimation`` x 500 Hz controller + physics steps)."""
        self.controller.on_policy_step(self.model, self.data, cmd)
        if cmd.mode == "pose":
            self.set_target_marker(cmd.pos, cmd.quat)

        for _ in range(self.decimation):
            ctrl = self.controller.compute_ctrl(self.model, self.data, cmd)
            self.data.ctrl[:7] = ctrl
            mujoco.mj_step(self.model, self.data)

        self._last_action = cmd
        self._step_count += 1
        obs = self._build_observation()
        info: dict[str, Any] = {
            "step": self._step_count,
            "time": obs.time,
            "actuation_mode": self.scene_cfg.actuation_mode,
        }
        return obs, info

    def _build_observation(self) -> Observation:
        reading = self.sensors.read(self.model, self.data, self.rng)
        return Observation(
            q=reading.q,
            dq=reading.dq,
            tau_measured=reading.tau_measured,
            tcp_pos=reading.tcp_pos,
            tcp_quat=reading.tcp_quat,
            tcp_vel=reading.tcp_vel,
            wrench_ft=reading.wrench_ft,
            wrench_jac=reading.wrench_jac,
            last_action=self._last_action,
            time=float(self.data.time),
        )
