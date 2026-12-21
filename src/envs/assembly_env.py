"""Phase 2 no-vision blind peg-in-hole assembly environment.

Wraps a Franka Panda armed with a welded ``mjfit`` peg and a kinematic mocap
socket. At every ``reset()``, an explicit or randomly sampled ``(dx, dy, dyaw)``
offset is applied directly to ``data.mocap_pos`` / ``data.mocap_quat`` without
recompiling the MuJoCo model.

Strict no-vision contract:
- ``Observation.nominal_hole_pos`` and ``Observation.nominal_hole_quat`` ALWAYS
  report the nominal (unshifted) ``mouth`` site pose.
- Ground-truth assembly metrics (``tip_in_mouth``, ``insertion_depth``,
  ``lateral_error``, ``is_inserted``, ``socket_offset``, ``contact_force_norm``,
  ``ncon``) are returned exclusively in ``info``.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from controllers.base import ActionCommand, BaseController
from controllers.math_utils import get_site_pose, rotvec_to_quat
from controllers.task_impedance import TaskSpaceImpedanceController
from envs.base_arm_env import Observation
from sim.scene_builder import (
    HOME_QPOS,
    TARGET_MOCAP_BODY,
    AssemblySceneConfig,
    build_assembly_model,
)
from sim.sensors import SensorNoiseConfig, SensorSuite, collect_subtree_bodies
from sim.workpieces import (
    MOUTH_SITE,
    SOCKET_BODY,
    TIP_SITE,
)


class AssemblyEnv:
    """No-vision Franka Panda peg-in-hole assembly environment (50 Hz / 500 Hz)."""

    def __init__(
        self,
        controller: BaseController | None = None,
        scene_cfg: AssemblySceneConfig | None = None,
        noise_cfg: SensorNoiseConfig | None = None,
        decimation: int = 10,
        offset_xy_range: float = 0.005,
        offset_yaw_range: float | None = None,
        success_depth_ratio: float = 0.95,
        success_lateral_margin: float = 0.0005,
        seed: int = 0,
    ) -> None:
        self.controller: BaseController = controller or TaskSpaceImpedanceController()

        if scene_cfg is None:
            scene_cfg = AssemblySceneConfig(actuation_mode=self.controller.actuation_mode)
        elif scene_cfg.actuation_mode != self.controller.actuation_mode:
            raise ValueError(
                f"Actuation mode mismatch: controller {type(self.controller).__name__} requires "
                f"actuation_mode={self.controller.actuation_mode!r}, but scene_cfg specifies "
                f"actuation_mode={scene_cfg.actuation_mode!r}."
            )

        self.scene_cfg = scene_cfg
        self.workpiece = scene_cfg.workpiece
        self.decimation = int(decimation)
        self.offset_xy_range = float(offset_xy_range)
        self.offset_yaw_range = (
            float(self.workpiece.socket_yaw_range)
            if offset_yaw_range is None
            else float(offset_yaw_range)
        )
        self.success_depth_ratio = float(success_depth_ratio)
        self.success_lateral_margin = float(success_lateral_margin)
        self.rng = np.random.default_rng(seed)

        self.model, self.data = build_assembly_model(self.scene_cfg)
        self.sensors = SensorSuite(self.model, noise_cfg=noise_cfg)

        self._tip_site_id = self._require_id(mujoco.mjtObj.mjOBJ_SITE, TIP_SITE)
        self._mouth_site_id = self._require_id(mujoco.mjtObj.mjOBJ_SITE, MOUTH_SITE)

        socket_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, SOCKET_BODY)
        socket_mocap_id = int(self.model.body_mocapid[socket_body_id])
        if socket_mocap_id < 0:
            raise RuntimeError(f"Socket body {SOCKET_BODY!r} must be a mocap body.")
        self._socket_mocap_id = socket_mocap_id

        # Collect entire kinematic subtree below the flange body so contact force
        # accounting covers the complete end-effector tool without hand-listing names.
        flange_body_name = "hand" if self.scene_cfg.hand else "attachment"
        flange_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, flange_body_name)
        self._tool_body_ids = frozenset(collect_subtree_bodies(self.model, flange_body_id))

        # Cache nominal (zero-offset) socket base and mouth world pose.
        self._nominal_socket_pos = np.asarray(self.scene_cfg.nominal_socket_pos, dtype=np.float64).copy()
        self._nominal_socket_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._nominal_hole_pos, self._nominal_hole_quat = get_site_pose(
            self.model, self.data, self._mouth_site_id
        )

        target_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, TARGET_MOCAP_BODY
        )
        self._target_mocap_id: int | None = (
            int(self.model.body_mocapid[target_body_id]) if target_body_id >= 0 else None
        )

        self._socket_offset = np.zeros(3, dtype=np.float64)
        self._last_action: ActionCommand | None = None
        self._step_count = 0
        self._step_peak_contact_force = 0.0
        self._episode_peak_contact_force = 0.0

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise RuntimeError(f"Required MuJoCo object {name!r} not found in model.")
        return int(obj_id)

    @property
    def dt(self) -> float:
        """Policy step duration [s] (``timestep * decimation``)."""
        return float(self.model.opt.timestep) * self.decimation

    @property
    def physics_dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def nominal_hole_pos(self) -> np.ndarray:
        """Nominal (unshifted) hole mouth position in world frame [m]."""
        return self._nominal_hole_pos.copy()

    @property
    def nominal_hole_quat(self) -> np.ndarray:
        """Nominal (unshifted) hole mouth orientation (w, x, y, z) in world frame."""
        return self._nominal_hole_quat.copy()

    def set_target_marker(
        self, pos: np.ndarray | None = None, quat: np.ndarray | None = None
    ) -> None:
        """Move optional visual-only mocap target marker if present in scene."""
        if self._target_mocap_id is None:
            return
        if pos is not None:
            self.data.mocap_pos[self._target_mocap_id] = np.asarray(pos, dtype=np.float64)
        if quat is not None:
            self.data.mocap_quat[self._target_mocap_id] = np.asarray(quat, dtype=np.float64)

    def _sample_or_validate_offset(
        self, offset: tuple[float, float, float] | np.ndarray | None
    ) -> np.ndarray:
        if offset is None:
            dx = float(self.rng.uniform(-self.offset_xy_range, self.offset_xy_range))
            dy = float(self.rng.uniform(-self.offset_xy_range, self.offset_xy_range))
            dyaw = (
                float(self.rng.uniform(-self.offset_yaw_range, self.offset_yaw_range))
                if self.offset_yaw_range > 0.0
                else 0.0
            )
            return np.array([dx, dy, dyaw], dtype=np.float64)
        arr = np.asarray(offset, dtype=np.float64).reshape(-1)
        if arr.shape != (3,):
            raise ValueError(f"offset must have shape (3,) as (dx, dy, dyaw), got {arr.shape}.")
        return arr.copy()

    def reset(
        self,
        offset: tuple[float, float, float] | np.ndarray | None = None,
        qpos: np.ndarray | None = None,
        seed: int | None = None,
    ) -> Observation:
        """Reset robot to ``HOME_QPOS`` (or ``qpos``) and position the mocap socket.

        Args:
            offset: Explicit ``(dx, dy, dyaw)`` socket offset [m, m, rad], or
                ``None`` to sample uniformly within ``offset_xy_range`` / ``offset_yaw_range``.
            qpos: Optional 7D initial joint configuration (defaults to ``HOME_QPOS``).
            seed: Optional RNG seed.

        Returns:
            No-vision :class:`Observation` containing only the nominal hole pose.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        q0 = HOME_QPOS if qpos is None else np.asarray(qpos, dtype=np.float64)
        self.data.qpos[:7] = q0
        self.data.qvel[:] = 0.0
        if self.scene_cfg.actuation_mode == "position":
            self.data.ctrl[:7] = q0
        else:
            self.data.ctrl[:7] = 0.0

        self._socket_offset = self._sample_or_validate_offset(offset)
        dx, dy, dyaw = self._socket_offset
        self.data.mocap_pos[self._socket_mocap_id] = self._nominal_socket_pos + np.array(
            [dx, dy, 0.0], dtype=np.float64
        )
        self.data.mocap_quat[self._socket_mocap_id] = rotvec_to_quat(
            np.array([0.0, 0.0, dyaw], dtype=np.float64)
        )

        mujoco.mj_forward(self.model, self.data)

        self.sensors.reset(self.rng)
        self.controller.reset(self.model, self.data)
        self._last_action = None
        self._step_count = 0
        self._step_peak_contact_force = 0.0
        self._episode_peak_contact_force = 0.0

        obs = self._build_observation()
        self.set_target_marker(obs.tcp_pos, obs.tcp_quat)
        return obs

    def step(self, cmd: ActionCommand) -> tuple[Observation, dict[str, Any]]:
        """Execute one 50 Hz policy step (``decimation`` x 500 Hz controller + physics steps)."""
        self.controller.on_policy_step(self.model, self.data, cmd)
        if cmd.mode == "pose":
            self.set_target_marker(cmd.pos, cmd.quat)

        step_peak = 0.0
        for _ in range(self.decimation):
            ctrl = self.controller.compute_ctrl(self.model, self.data, cmd)
            self.data.ctrl[:7] = ctrl
            mujoco.mj_step(self.model, self.data)
            sub_force = self._compute_contact_force_norm()
            if sub_force > step_peak:
                step_peak = sub_force

        self._step_peak_contact_force = step_peak
        if step_peak > self._episode_peak_contact_force:
            self._episode_peak_contact_force = step_peak

        self._last_action = cmd
        self._step_count += 1
        obs = self._build_observation()
        info = self.get_info()
        return obs, info

    def _compute_contact_force_norm(self) -> float:
        """Compute true noiseless net contact force norm [N] acting on the tool subtree."""
        ncon = int(self.data.ncon)
        if ncon == 0:
            return 0.0
        net_force = np.zeros(3, dtype=np.float64)
        cf = np.zeros(6, dtype=np.float64)
        for i in range(ncon):
            c = self.data.contact[i]
            body1 = int(self.model.geom_bodyid[c.geom1])
            body2 = int(self.model.geom_bodyid[c.geom2])
            in1 = body1 in self._tool_body_ids
            in2 = body2 in self._tool_body_ids
            if in1 == in2:
                # Ignore contacts unrelated to the tool (both outside) or internal to the tool.
                continue
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            # c.frame rows are [normal, tangent1, tangent2] in world frame;
            # cf[:3] is the force exerted by geom1 on geom2 in contact frame.
            f_world = c.frame.reshape(3, 3).T @ cf[:3]
            if in2:
                net_force += f_world
            else:
                net_force -= f_world
        return float(np.linalg.norm(net_force))

    def _compute_yaw_error_rad(self, R_tip: np.ndarray, R_mouth: np.ndarray) -> float:
        """Minimum symmetry-reduced yaw error [rad] of ``tip`` relative to ``mouth`` around z."""
        symmetry = int(self.workpiece.symmetry)
        if symmetry <= 0:
            return 0.0
        R_rel = R_mouth.T @ R_tip
        yaw = math.atan2(float(R_rel[1, 0]), float(R_rel[0, 0]))
        period = (2.0 * math.pi) / symmetry
        folded = ((yaw + 0.5 * period) % period) - 0.5 * period
        return float(abs(folded))

    def get_info(self) -> dict[str, Any]:
        """Return ground-truth assembly metrics (never exposed in ``Observation``)."""
        tip_pos = self.data.site_xpos[self._tip_site_id]
        R_tip = self.data.site_xmat[self._tip_site_id].reshape(3, 3)
        mouth_pos = self.data.site_xpos[self._mouth_site_id]
        R_mouth = self.data.site_xmat[self._mouth_site_id].reshape(3, 3)

        tip_in_mouth = R_mouth.T @ (tip_pos - mouth_pos)
        insertion_depth = float(max(0.0, -tip_in_mouth[2]))
        lateral_error = float(np.linalg.norm(tip_in_mouth[:2]))
        yaw_error_rad = self._compute_yaw_error_rad(R_tip, R_mouth)

        depth_thresh = self.success_depth_ratio * self.workpiece.hole_depth
        lateral_thresh = self.workpiece.clearance + self.success_lateral_margin
        is_inserted = bool(
            insertion_depth >= depth_thresh and lateral_error <= lateral_thresh
        )

        return {
            "step": self._step_count,
            "time": float(self.data.time),
            "actuation_mode": self.scene_cfg.actuation_mode,
            "tip_in_mouth": tip_in_mouth.copy(),
            "insertion_depth": insertion_depth,
            "lateral_error": lateral_error,
            "yaw_error_rad": yaw_error_rad,
            "is_inserted": is_inserted,
            "socket_offset": self._socket_offset.copy(),
            "contact_force_norm": self._compute_contact_force_norm(),
            "step_peak_contact_force": self._step_peak_contact_force,
            "episode_peak_contact_force": self._episode_peak_contact_force,
            "ncon": int(self.data.ncon),
        }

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
            nominal_hole_pos=self._nominal_hole_pos.copy(),
            nominal_hole_quat=self._nominal_hole_quat.copy(),
            last_action=self._last_action,
            time=float(self.data.time),
        )
