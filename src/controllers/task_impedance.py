"""Cartesian task-space impedance controller (torque actuation mode).

Ported to pure NumPy/MuJoCo from ``JeanElsner/mjlab_assembly``'s
``TaskSpaceImpedanceAction`` (verified on a real Franka Panda):

    tau = J^T [ K * e + D * (v_des - v) + F_ff ] + N^T u_posture

with unit-mass critical damping ``D = 2 * zeta * sqrt(K)``, pose-error leashing
to cap maximum contact force, and kinematic or dynamically consistent null-space
posture stabilization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from controllers.base import ActionCommand, ActuationMode, BaseController
from controllers.math_utils import (
    clip_norm,
    get_arm_indices,
    get_site_jacobian,
    get_site_pose,
    quat_error_rotvec,
    quat_inv,
    quat_mul,
    quat_normalize,
    rotvec_to_quat,
    twist_z,
)
from sim.scene_builder import ARM_JOINT_NAMES, EFFORT_LIMITS, TCP_SITE


@dataclass
class TaskImpedanceConfig:
    """Configuration for :class:`TaskSpaceImpedanceController`."""

    site_name: str = TCP_SITE
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    k_pos: float | tuple[float, float, float] = 600.0
    k_rot: float | tuple[float, float, float] = 45.0
    zeta: float = 1.0
    zeta_rot: float | None = 0.5  # None uses zeta; 0.5 avoids over-damping light wrist inertia
    leash_pos: float = 0.05  # [m] max position error norm (bounds contact force <= K * leash)
    leash_rot: float = 0.5  # [rad] max rotation error norm
    lock_tilt: bool = False
    lock_yaw: bool = False
    nullspace: Literal["kinematic", "dynamic"] = "kinematic"
    posture_kp: float = 10.0
    jacobian_damping: float = 1e-4
    tau_limit: np.ndarray | None = None


class TaskSpaceImpedanceController(BaseController):
    """Torque-mode Cartesian impedance controller with null-space posture term."""

    actuation_mode: ActuationMode = "torque"

    def __init__(self, cfg: TaskImpedanceConfig | None = None) -> None:
        self.cfg = cfg or TaskImpedanceConfig()
        self._k_default = self._build_stiffness_vec(self.cfg.k_pos, self.cfg.k_rot)
        self._tau_limit = (
            EFFORT_LIMITS.copy()
            if self.cfg.tau_limit is None
            else np.asarray(self.cfg.tau_limit, dtype=np.float64)
        )
        self._site_id: int | None = None
        self._qpos_ids: np.ndarray | None = None
        self._dof_ids: np.ndarray | None = None
        self._q_posture: np.ndarray | None = None
        self._x_ref: np.ndarray | None = None
        self._q_ref: np.ndarray | None = None
        self._q0: np.ndarray | None = None
        self._K: np.ndarray = self._k_default.copy()

    @staticmethod
    def _build_stiffness_vec(
        k_pos: float | tuple[float, float, float],
        k_rot: float | tuple[float, float, float],
    ) -> np.ndarray:
        kp = (k_pos, k_pos, k_pos) if isinstance(k_pos, (int, float)) else k_pos
        kr = (k_rot, k_rot, k_rot) if isinstance(k_rot, (int, float)) else k_rot
        return np.array([*kp, *kr], dtype=np.float64)

    def _ensure_initialized(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self._site_id is None:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.cfg.site_name)
            if sid < 0:
                raise ValueError(f"Site {self.cfg.site_name!r} not found in model.")
            self._site_id = int(sid)
            self._qpos_ids, self._dof_ids, _, _ = get_arm_indices(model, self.cfg.joint_names)
        if self._x_ref is None or self._q_ref is None or self._q_posture is None:
            pos, quat = get_site_pose(model, data, self._site_id)
            self._x_ref = pos.copy()
            self._q_ref = quat.copy()
            self._q0 = quat.copy()
            self._q_posture = data.qpos[self._qpos_ids].copy()

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._site_id = None
        self._x_ref = None
        self._q_ref = None
        self._q0 = None
        self._q_posture = None
        self._K = self._k_default.copy()
        self._ensure_initialized(model, data)

    def on_policy_step(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> None:
        """Update integrated reference pose once per 50 Hz policy step."""
        self._ensure_initialized(model, data)
        assert self._site_id is not None and self._x_ref is not None and self._q_ref is not None
        assert self._q0 is not None

        if cmd.stiffness is not None:
            self._K = np.asarray(cmd.stiffness, dtype=np.float64)
        else:
            self._K = self._k_default.copy()

        pos, quat = get_site_pose(model, data, self._site_id)

        if cmd.mode == "pose":
            if cmd.pos is not None:
                self._x_ref = np.asarray(cmd.pos, dtype=np.float64).copy()
            if cmd.quat is not None:
                self._q_ref = quat_normalize(cmd.quat)
        elif cmd.mode == "delta_pose":
            dpos = (
                np.zeros(3, dtype=np.float64)
                if cmd.delta_pos is None
                else np.asarray(cmd.delta_pos, dtype=np.float64)
            )
            drot = (
                np.zeros(3, dtype=np.float64)
                if cmd.delta_rotvec is None
                else np.asarray(cmd.delta_rotvec, dtype=np.float64)
            )
            if self.cfg.lock_tilt:
                drot = drot.copy()
                drot[0] = 0.0
                drot[1] = 0.0
            if self.cfg.lock_yaw:
                drot = drot.copy()
                drot[2] = 0.0

            self._x_ref = pos + clip_norm((self._x_ref + dpos) - pos, self.cfg.leash_pos)
            q_next = quat_mul(rotvec_to_quat(drot), self._q_ref)
            rot_err = clip_norm(quat_error_rotvec(q_next, quat), self.cfg.leash_rot)
            self._q_ref = quat_mul(rotvec_to_quat(rot_err), quat)
            if self.cfg.lock_tilt:
                # Re-anchor keeps only twist about world z relative to start orientation.
                self._q_ref = quat_mul(twist_z(quat_mul(self._q_ref, quat_inv(self._q0))), self._q0)
        elif cmd.mode == "wrench":
            # Keep reference synced to current pose; wrench mode applies pure feedforward wrench.
            self._x_ref = pos.copy()
            self._q_ref = quat.copy()
        else:
            raise ValueError(
                f"TaskSpaceImpedanceController does not support ActionCommand mode={cmd.mode!r}. "
                "Expected 'pose', 'delta_pose', or 'wrench'."
            )

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        self._ensure_initialized(model, data)
        assert self._site_id is not None and self._qpos_ids is not None and self._dof_ids is not None
        assert self._x_ref is not None and self._q_ref is not None and self._q_posture is not None

        pos, quat = get_site_pose(model, data, self._site_id)
        J = get_site_jacobian(model, data, self._site_id, self._dof_ids)  # (6, 7)
        qd = data.qvel[self._dof_ids]
        twist = J @ qd  # (6,)

        f_ff = (
            np.zeros(6, dtype=np.float64)
            if cmd.wrench is None
            else np.asarray(cmd.wrench, dtype=np.float64)
        )

        if cmd.mode == "wrench":
            wrench_cmd = f_ff
        else:
            pos_err = clip_norm(self._x_ref - pos, self.cfg.leash_pos)
            rot_err = clip_norm(quat_error_rotvec(self._q_ref, quat), self.cfg.leash_rot)
            e = np.concatenate([pos_err, rot_err])
            v_des = (
                np.zeros(6, dtype=np.float64)
                if cmd.vel is None
                else np.asarray(cmd.vel, dtype=np.float64)
            )
            z_rot = self.cfg.zeta if self.cfg.zeta_rot is None else self.cfg.zeta_rot
            zeta_vec = np.array(
                [self.cfg.zeta, self.cfg.zeta, self.cfg.zeta, z_rot, z_rot, z_rot],
                dtype=np.float64,
            )
            D = 2.0 * zeta_vec * np.sqrt(np.maximum(self._K, 0.0))
            wrench_cmd = self._K * e + D * (v_des - twist) + f_ff

        tau = J.T @ wrench_cmd

        if self.cfg.posture_kp > 0.0:
            tau = tau + self._posture_torque(model, data, J, qd)

        return np.clip(tau, -self._tau_limit, self._tau_limit)

    def _posture_torque(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        J: np.ndarray,
        qd: np.ndarray,
    ) -> np.ndarray:
        assert self._qpos_ids is not None and self._dof_ids is not None and self._q_posture is not None
        q = data.qpos[self._qpos_ids]
        kp = self.cfg.posture_kp
        kd = 2.0 * math.sqrt(kp)
        u = kp * (self._q_posture - q) - kd * qd
        eye = np.eye(J.shape[1], dtype=np.float64)

        if self.cfg.nullspace == "kinematic":
            jjt = J @ J.T + (self.cfg.jacobian_damping**2) * np.eye(6, dtype=np.float64)
            N = eye - J.T @ np.linalg.solve(jjt, J)
            return N @ u

        # Dynamically consistent null-space projector: N^T = I - J^T Lambda J M^-1.
        M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, M_full, data.qM)
        M = M_full[np.ix_(self._dof_ids, self._dof_ids)]
        M_inv = np.linalg.inv(M)
        jm_inv_jt = J @ M_inv @ J.T + (self.cfg.jacobian_damping**2) * np.eye(6, dtype=np.float64)
        lam = np.linalg.inv(jm_inv_jt)
        N_T = eye - J.T @ lam @ J @ M_inv
        return N_T @ (M @ u)
