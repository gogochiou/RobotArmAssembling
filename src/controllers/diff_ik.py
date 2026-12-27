"""Differential IK controller with null-space posture control (position actuation mode).

Follows ``kevinzakka/mjctrl/diffik_nullspace.py``: computes a damped
least-squares joint velocity toward the desired TCP pose (plus optional
feedforward twist and null-space posture velocity), integrates with
``integration_dt`` matching the position servo's velocity-lag time constant
(``kv / kp = 0.1 s`` in Menagerie's Panda XML), and outputs clipped target
joint angles ``q_des`` to MuJoCo's built-in position servos.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    quat_to_mat,
    rotvec_to_quat,
    swing_twist_axis,
    twist_z,
)
from sim.scene_builder import ARM_JOINT_NAMES, TCP_SITE

DEFAULT_NULLSPACE_KN = (10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 5.0)
_Q_Y_PI = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)


@dataclass
class DiffIKConfig:
    """Configuration for :class:`DiffIKController`."""

    site_name: str = TCP_SITE
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    kp_pos: float = 10.0  # [1/s] proportional gain on position error
    kp_rot: float = 10.0  # [1/s] proportional gain on orientation error
    integration_dt: float = 0.1  # [s] matches Menagerie Panda servo kv/kp = 450/4500 = 0.1 s
    damping: float = 1e-3  # damped least-squares regularization lambda
    max_angvel: float = 2.5  # [rad/s] max per-joint angular velocity command
    nullspace_kn: tuple[float, ...] = DEFAULT_NULLSPACE_KN
    leash_pos: float = 0.05  # [m] bounds delta_pose reference distance
    leash_rot: float = 0.5  # [rad]
    lock_tilt: bool = False
    lock_yaw: bool = False
    joint_margin: float = 0.02  # [rad] safety margin from hard joint limits
    adaptive_dls_sigma0: float = 0.0  # 0.0 disables adaptive singular-value damping
    adaptive_dls_max_damping: float = 0.08
    joint_limit_avoidance_kn: float = 0.0  # null-space joint-limit repulsive gain [1/s]
    joint_limit_margin: float = 0.15  # [rad] activation distance from hard joint limits

    def __post_init__(self) -> None:
        if self.damping < 0.0:
            raise ValueError(f"damping must be non-negative, got {self.damping}.")
        if self.integration_dt <= 0.0:
            raise ValueError(f"integration_dt must be positive, got {self.integration_dt}.")
        if self.adaptive_dls_sigma0 < 0.0 or self.adaptive_dls_max_damping < 0.0:
            raise ValueError("adaptive_dls_sigma0 and adaptive_dls_max_damping must be non-negative.")
        if self.joint_limit_avoidance_kn < 0.0 or self.joint_limit_margin < 0.0:
            raise ValueError("joint_limit_avoidance_kn and joint_limit_margin must be non-negative.")
        if self.leash_pos <= 0.0 or self.leash_rot <= 0.0:
            raise ValueError(
                f"leash_pos and leash_rot must be positive, got leash_pos={self.leash_pos}, leash_rot={self.leash_rot}."
            )


class DiffIKController(BaseController):
    """Position-mode differential IK controller mirroring ``mjctrl/diffik_nullspace.py``."""

    actuation_mode: ActuationMode = "position"

    def __init__(self, cfg: DiffIKConfig | None = None) -> None:
        self.cfg = cfg or DiffIKConfig()
        self._kn = np.asarray(self.cfg.nullspace_kn, dtype=np.float64)
        self._site_id: int | None = None
        self._qpos_ids: np.ndarray | None = None
        self._dof_ids: np.ndarray | None = None
        self._q_min: np.ndarray | None = None
        self._q_max: np.ndarray | None = None
        self._q_min_hard: np.ndarray | None = None
        self._q_max_hard: np.ndarray | None = None
        self._q_posture: np.ndarray | None = None
        self._x_ref: np.ndarray | None = None
        self._q_ref: np.ndarray | None = None
        self._q0: np.ndarray | None = None

    def _ensure_initialized(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self._site_id is None:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.cfg.site_name)
            if sid < 0:
                raise ValueError(f"Site {self.cfg.site_name!r} not found in model.")
            self._site_id = int(sid)
            self._qpos_ids, self._dof_ids, q_min, q_max = get_arm_indices(
                model, self.cfg.joint_names
            )
            self._q_min_hard = q_min.copy()
            self._q_max_hard = q_max.copy()
            self._q_min = q_min + self.cfg.joint_margin
            self._q_max = q_max - self.cfg.joint_margin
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
        self._ensure_initialized(model, data)

    def on_policy_step(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> None:
        self._ensure_initialized(model, data)
        assert self._site_id is not None and self._x_ref is not None and self._q_ref is not None
        assert self._q0 is not None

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
            if cmd.task_quat is not None:
                q_T = quat_normalize(cmd.task_quat)
                R_T = quat_to_mat(q_T)
                z_T = R_T[:, 2]
                q_anchor = quat_normalize(quat_mul(q_T, _Q_Y_PI))
                if self.cfg.lock_tilt or self.cfg.lock_yaw:
                    drot_T = R_T.T @ drot
                    if self.cfg.lock_tilt:
                        drot_T[0] = 0.0
                        drot_T[1] = 0.0
                    if self.cfg.lock_yaw:
                        drot_T[2] = 0.0
                    drot = R_T @ drot_T
                self._x_ref = pos + clip_norm((self._x_ref + dpos) - pos, self.cfg.leash_pos)
                q_next = quat_mul(rotvec_to_quat(drot), self._q_ref)
                rot_err_T = clip_norm(
                    R_T.T @ quat_error_rotvec(q_next, quat), self.cfg.leash_rot
                )
                self._q_ref = quat_mul(rotvec_to_quat(R_T @ rot_err_T), quat)
                if self.cfg.lock_tilt:
                    q_rel = quat_mul(self._q_ref, quat_inv(q_anchor))
                    self._q_ref = quat_normalize(
                        quat_mul(swing_twist_axis(q_rel, z_T), q_anchor)
                    )
            else:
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
                    self._q_ref = quat_mul(
                        twist_z(quat_mul(self._q_ref, quat_inv(self._q0))), self._q0
                    )
        else:
            raise ValueError(
                f"DiffIKController does not support ActionCommand mode={cmd.mode!r}. "
                "Expected 'pose' or 'delta_pose'."
            )

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        self._ensure_initialized(model, data)
        assert (
            self._site_id is not None
            and self._qpos_ids is not None
            and self._dof_ids is not None
            and self._q_min is not None
            and self._q_max is not None
            and self._q_min_hard is not None
            and self._q_max_hard is not None
            and self._x_ref is not None
            and self._q_ref is not None
            and self._q_posture is not None
        )

        pos, quat = get_site_pose(model, data, self._site_id)
        pos_err = self._x_ref - pos
        rot_err = quat_error_rotvec(self._q_ref, quat)

        twist = np.concatenate([self.cfg.kp_pos * pos_err, self.cfg.kp_rot * rot_err])
        if cmd.vel is not None:
            twist = twist + np.asarray(cmd.vel, dtype=np.float64)

        J = get_site_jacobian(model, data, self._site_id, self._dof_ids)  # (6, 7)
        lam = float(self.cfg.damping)
        if self.cfg.adaptive_dls_sigma0 > 0.0:
            sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
            ratio = max(0.0, 1.0 - sigma_min / float(self.cfg.adaptive_dls_sigma0))
            lam = lam + float(self.cfg.adaptive_dls_max_damping) * (ratio * ratio)

        jjt = J @ J.T + (lam * lam) * np.eye(6, dtype=np.float64)
        J_pinv = J.T @ np.linalg.inv(jjt)

        q = data.qpos[self._qpos_ids]
        dq = J_pinv @ twist

        # Null-space posture + optional joint-limit avoidance velocity.
        dq_null = self._kn * (self._q_posture - q)
        if self.cfg.joint_limit_avoidance_kn > 0.0:
            margin = float(self.cfg.joint_limit_margin)
            lo_pen = np.maximum(0.0, (self._q_min_hard + margin) - q)
            hi_pen = np.maximum(0.0, q - (self._q_max_hard - margin))
            dq_null = dq_null + float(self.cfg.joint_limit_avoidance_kn) * (lo_pen - hi_pen)
        N = np.eye(J.shape[1], dtype=np.float64) - J_pinv @ J
        dq = dq + N @ dq_null

        # Preserve joint velocity direction while respecting max_angvel.
        if self.cfg.max_angvel > 0.0:
            dq_max = float(np.max(np.abs(dq)))
            if dq_max > self.cfg.max_angvel:
                dq = dq * (self.cfg.max_angvel / dq_max)

        q_des = q + dq * self.cfg.integration_dt
        return np.clip(q_des, self._q_min, self._q_max)
