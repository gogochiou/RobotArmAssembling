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
    quat_to_mat,
    rotvec_to_quat,
    skew,
    swing_twist_axis,
    twist_z,
)
from sim.scene_builder import ARM_JOINT_NAMES, EFFORT_LIMITS, TCP_SITE

_Q_Y_PI = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)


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
    damping_mode: Literal["unit_mass", "inertia_shaped"] = "unit_mass"
    inertia_zeta: float = 0.9  # scalar damping ratio for mode-crossing-free double diagonalization
    inertia_trans_max: float = 30.0  # [kg] upper cap on effective translational inertia
    inertia_rot_max: float = 3.0  # [kg*m^2] upper cap on effective rotational inertia
    use_active_rcc: bool = False
    default_compliance_offset_local: tuple[float, float, float] | None = None
    joint_limit_avoidance_kp: float = 0.0  # [N*m/rad] smooth repulsive torque inside margin
    joint_limit_margin: float = 0.15  # [rad]
    inertia_update_stride: int = 1  # substeps between OSIM/D_W recomputes (1 = every substep)

    def __post_init__(self) -> None:
        if self.damping_mode not in ("unit_mass", "inertia_shaped"):
            raise ValueError(
                f"damping_mode must be 'unit_mass' or 'inertia_shaped', got {self.damping_mode!r}."
            )
        if self.nullspace not in ("kinematic", "dynamic"):
            raise ValueError(
                f"nullspace must be 'kinematic' or 'dynamic', got {self.nullspace!r}."
            )
        if self.inertia_trans_max <= 0.0 or self.inertia_rot_max <= 0.0:
            raise ValueError("inertia_trans_max and inertia_rot_max must be positive.")
        if self.inertia_zeta < 0.0:
            raise ValueError(f"inertia_zeta must be non-negative, got {self.inertia_zeta}.")
        if self.joint_limit_avoidance_kp < 0.0:
            raise ValueError(
                f"joint_limit_avoidance_kp must be non-negative, got {self.joint_limit_avoidance_kp}."
            )
        if self.joint_limit_margin < 0.0:
            raise ValueError(
                f"joint_limit_margin must be non-negative, got {self.joint_limit_margin}."
            )
        if self.leash_pos <= 0.0 or self.leash_rot <= 0.0:
            raise ValueError("leash_pos and leash_rot must be positive.")
        if (
            not isinstance(self.inertia_update_stride, int)
            or isinstance(self.inertia_update_stride, bool)
            or self.inertia_update_stride < 1
        ):
            raise ValueError(
                f"inertia_update_stride must be an integer >= 1, got {self.inertia_update_stride!r}."
            )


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
        self._q_min: np.ndarray | None = None
        self._q_max: np.ndarray | None = None
        self._q_posture: np.ndarray | None = None
        self._x_ref: np.ndarray | None = None
        self._q_ref: np.ndarray | None = None
        self._q0: np.ndarray | None = None
        self._K: np.ndarray = self._k_default.copy()
        self._inertia_step: int = 0
        self._cached_M: np.ndarray | None = None
        self._cached_lam: np.ndarray | None = None
        self._cached_D_W: np.ndarray | None = None
        self._cached_K: np.ndarray | None = None
        self._cached_task_quat: np.ndarray | None = None
        self._cached_o_local: np.ndarray | None = None

    def _invalidate_inertia_cache(self) -> None:
        self._inertia_step = 0
        self._cached_M = None
        self._cached_lam = None
        self._cached_D_W = None
        self._cached_K = None
        self._cached_task_quat = None
        self._cached_o_local = None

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
            self._qpos_ids, self._dof_ids, self._q_min, self._q_max = get_arm_indices(
                model, self.cfg.joint_names
            )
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
        self._invalidate_inertia_cache()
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
            o_local = self._resolve_compliance_offset(cmd)
            if o_local is not None:
                R_tcp = quat_to_mat(quat)
                R_ref = quat_to_mat(self._q_ref)
                p_c = pos + R_tcp @ o_local
                p_c_ref = self._x_ref + R_ref @ o_local
            else:
                p_c = pos
                p_c_ref = self._x_ref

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
                p_c_next = p_c + clip_norm((p_c_ref + dpos) - p_c, self.cfg.leash_pos)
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

                p_c_next = p_c + clip_norm((p_c_ref + dpos) - p_c, self.cfg.leash_pos)
                q_next = quat_mul(rotvec_to_quat(drot), self._q_ref)
                rot_err = clip_norm(quat_error_rotvec(q_next, quat), self.cfg.leash_rot)
                self._q_ref = quat_mul(rotvec_to_quat(rot_err), quat)
                if self.cfg.lock_tilt:
                    # Re-anchor keeps only twist about world z relative to start orientation.
                    self._q_ref = quat_mul(
                        twist_z(quat_mul(self._q_ref, quat_inv(self._q0))), self._q0
                    )

            if o_local is not None:
                self._x_ref = p_c_next - quat_to_mat(self._q_ref) @ o_local
            else:
                self._x_ref = p_c_next
        elif cmd.mode == "wrench":
            # Keep reference synced to current pose; wrench mode applies pure feedforward wrench.
            self._x_ref = pos.copy()
            self._q_ref = quat.copy()
        else:
            raise ValueError(
                f"TaskSpaceImpedanceController does not support ActionCommand mode={cmd.mode!r}. "
                "Expected 'pose', 'delta_pose', or 'wrench'."
            )

    def _resolve_compliance_offset(self, cmd: ActionCommand) -> np.ndarray | None:
        if not self.cfg.use_active_rcc:
            return None
        if cmd.compliance_offset_local is not None:
            o = np.asarray(cmd.compliance_offset_local, dtype=np.float64).reshape(3)
            return o if bool(np.any(o != 0.0)) else None
        if self.cfg.default_compliance_offset_local is not None:
            o = np.asarray(self.cfg.default_compliance_offset_local, dtype=np.float64).reshape(3)
            return o if bool(np.any(o != 0.0)) else None
        return None

    def _compute_osim_and_damping(
        self,
        M: np.ndarray,
        J: np.ndarray,
        K_W: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute scale-normalized OSIM ``Lambda(q)`` and smooth ``D_W(q)`` (eq. 2.3)."""
        M_inv_Jt = np.linalg.solve(M, J.T)  # (7, 6)
        mob = J @ M_inv_Jt
        mob = 0.5 * (mob + mob.T)

        s_inv = np.array(
            [
                math.sqrt(self.cfg.inertia_trans_max),
                math.sqrt(self.cfg.inertia_trans_max),
                math.sqrt(self.cfg.inertia_trans_max),
                math.sqrt(self.cfg.inertia_rot_max),
                math.sqrt(self.cfg.inertia_rot_max),
                math.sqrt(self.cfg.inertia_rot_max),
            ],
            dtype=np.float64,
        )
        mob_scaled = (s_inv[:, None] * mob) * s_inv[None, :]
        mob_scaled = 0.5 * (mob_scaled + mob_scaled.T)
        eigvals, V = np.linalg.eigh(mob_scaled)
        gamma_safe = np.maximum(eigvals, 1.0)
        lam_scaled = (V * (1.0 / gamma_safe)[None, :]) @ V.T
        lam = (s_inv[:, None] * lam_scaled) * s_inv[None, :]
        lam = 0.5 * (lam + lam.T)

        L = np.linalg.cholesky(lam)  # lam = L @ L.T
        tmp = np.linalg.solve(L, K_W)
        K_tilde = np.linalg.solve(L, tmp.T).T
        K_tilde = 0.5 * (K_tilde + K_tilde.T)
        sig_vals, U = np.linalg.eigh(K_tilde)
        sqrt_sig = np.sqrt(np.maximum(sig_vals, 0.0))
        LU = L @ U
        D_W = 2.0 * float(self.cfg.inertia_zeta) * ((LU * sqrt_sig[None, :]) @ LU.T)
        D_W = 0.5 * (D_W + D_W.T)
        return lam, D_W

    def compute_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: ActionCommand
    ) -> np.ndarray:
        self._ensure_initialized(model, data)
        assert self._site_id is not None and self._qpos_ids is not None and self._dof_ids is not None
        assert self._x_ref is not None and self._q_ref is not None and self._q_posture is not None

        pos, quat = get_site_pose(model, data, self._site_id)
        J_tcp = get_site_jacobian(model, data, self._site_id, self._dof_ids)  # (6, 7)
        qd = data.qvel[self._dof_ids]

        f_ff = (
            np.zeros(6, dtype=np.float64)
            if cmd.wrench is None
            else np.asarray(cmd.wrench, dtype=np.float64)
        )

        # Build joint-space mass matrix M once if needed for inertia_shaped or dynamic nullspace.
        M: np.ndarray | None = None
        lam_cached: np.ndarray | None = None
        J_ctrl = J_tcp

        if cmd.mode == "wrench":
            self._invalidate_inertia_cache()
            tau = J_tcp.T @ f_ff
        else:
            R_T = quat_to_mat(cmd.task_quat) if cmd.task_quat is not None else np.eye(3, dtype=np.float64)
            v_tcp_des = (
                np.zeros(6, dtype=np.float64)
                if cmd.vel is None
                else np.asarray(cmd.vel, dtype=np.float64)
            )

            o_local = self._resolve_compliance_offset(cmd)
            if o_local is not None:
                # Exact Active RCC at compliance center C (eq. 2.4).
                R_tcp = quat_to_mat(quat)
                R_ref = quat_to_mat(self._q_ref)
                r_W = R_tcp @ o_local
                p_c = pos + r_W
                p_c_ref = self._x_ref + R_ref @ o_local
                S = np.eye(6, dtype=np.float64)
                S[:3, 3:] = -skew(r_W)
                J_ctrl = S @ J_tcp
                v_des = S @ v_tcp_des
            else:
                p_c = pos
                p_c_ref = self._x_ref
                J_ctrl = J_tcp
                v_des = v_tcp_des

            twist_c = J_ctrl @ qd
            if cmd.task_quat is not None:
                pos_err_T = clip_norm(R_T.T @ (p_c_ref - p_c), self.cfg.leash_pos)
                rot_err_T = clip_norm(
                    R_T.T @ quat_error_rotvec(self._q_ref, quat), self.cfg.leash_rot
                )
                f_spring_W = np.concatenate(
                    [
                        R_T @ (self._K[:3] * pos_err_T),
                        R_T @ (self._K[3:] * rot_err_T),
                    ]
                )
            else:
                pos_err = clip_norm(p_c_ref - p_c, self.cfg.leash_pos)
                rot_err = clip_norm(quat_error_rotvec(self._q_ref, quat), self.cfg.leash_rot)
                e = np.concatenate([pos_err, rot_err])
                f_spring_W = self._K * e

            v_err = v_des - twist_c
            if self.cfg.damping_mode == "inertia_shaped":
                stride = self.cfg.inertia_update_stride
                tq_raw = (
                    None
                    if cmd.task_quat is None
                    else np.asarray(cmd.task_quat, dtype=np.float64).reshape(4)
                )
                cache_valid = (
                    stride > 1
                    and self._cached_D_W is not None
                    and self._cached_M is not None
                    and self._cached_lam is not None
                    and (self._inertia_step % stride) != 0
                    and self._cached_K is not None
                    and np.array_equal(self._K, self._cached_K)
                    and (
                        (tq_raw is None and self._cached_task_quat is None)
                        or (
                            tq_raw is not None
                            and self._cached_task_quat is not None
                            and np.array_equal(tq_raw, self._cached_task_quat)
                        )
                    )
                    and (
                        (o_local is None and self._cached_o_local is None)
                        or (
                            o_local is not None
                            and self._cached_o_local is not None
                            and np.array_equal(o_local, self._cached_o_local)
                        )
                    )
                )
                if cache_valid:
                    M = self._cached_M
                    lam_cached = self._cached_lam
                    D_W = self._cached_D_W
                    self._inertia_step += 1
                else:
                    M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
                    mujoco.mj_fullM(model, data, M_full)
                    M = M_full[np.ix_(self._dof_ids, self._dof_ids)]
                    M = 0.5 * (M + M.T)

                    K_W = np.zeros((6, 6), dtype=np.float64)
                    if cmd.task_quat is not None:
                        K_W[:3, :3] = (R_T * self._K[:3][None, :]) @ R_T.T
                        K_W[3:, 3:] = (R_T * self._K[3:][None, :]) @ R_T.T
                    else:
                        K_W = np.diag(self._K)

                    lam_cached, D_W = self._compute_osim_and_damping(M, J_ctrl, K_W)
                    if stride > 1:
                        self._cached_M = M
                        self._cached_lam = lam_cached
                        self._cached_D_W = D_W
                        self._cached_K = self._K.copy()
                        self._cached_task_quat = None if tq_raw is None else tq_raw.copy()
                        self._cached_o_local = None if o_local is None else o_local.copy()
                        self._inertia_step = 1
                f_damp_W = D_W @ v_err
            else:
                z_rot = self.cfg.zeta if self.cfg.zeta_rot is None else self.cfg.zeta_rot
                zeta_vec = np.array(
                    [self.cfg.zeta, self.cfg.zeta, self.cfg.zeta, z_rot, z_rot, z_rot],
                    dtype=np.float64,
                )
                D_diag = 2.0 * zeta_vec * np.sqrt(np.maximum(self._K, 0.0))
                if cmd.task_quat is not None:
                    v_err_T = np.concatenate([R_T.T @ v_err[:3], R_T.T @ v_err[3:]])
                    f_damp_W = np.concatenate(
                        [R_T @ (D_diag[:3] * v_err_T[:3]), R_T @ (D_diag[3:] * v_err_T[3:])]
                    )
                else:
                    f_damp_W = D_diag * v_err

            # Feedforward TCP wrench maps strictly through J_tcp^T (Section 2.4).
            if o_local is not None:
                tau = J_ctrl.T @ (f_spring_W + f_damp_W) + J_tcp.T @ f_ff
            else:
                tau = J_tcp.T @ (f_spring_W + f_damp_W + f_ff)

        if self.cfg.posture_kp > 0.0 or self.cfg.joint_limit_avoidance_kp > 0.0:
            tau = tau + self._posture_torque(model, data, J_ctrl, qd, M=M, lam=lam_cached)

        return np.clip(tau, -self._tau_limit, self._tau_limit)

    def _posture_torque(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        J: np.ndarray,
        qd: np.ndarray,
        *,
        M: np.ndarray | None = None,
        lam: np.ndarray | None = None,
    ) -> np.ndarray:
        assert (
            self._qpos_ids is not None
            and self._dof_ids is not None
            and self._q_posture is not None
            and self._q_min is not None
            and self._q_max is not None
        )
        q = data.qpos[self._qpos_ids]
        u = np.zeros_like(q)
        if self.cfg.posture_kp > 0.0:
            kp = self.cfg.posture_kp
            kd = 2.0 * math.sqrt(kp)
            u = u + kp * (self._q_posture - q) - kd * qd
        if self.cfg.joint_limit_avoidance_kp > 0.0:
            margin = float(self.cfg.joint_limit_margin)
            lo_pen = np.maximum(0.0, (self._q_min + margin) - q)
            hi_pen = np.maximum(0.0, q - (self._q_max - margin))
            u = u + float(self.cfg.joint_limit_avoidance_kp) * (lo_pen - hi_pen)

        eye = np.eye(J.shape[1], dtype=np.float64)

        if self.cfg.nullspace == "kinematic":
            jjt = J @ J.T + (self.cfg.jacobian_damping**2) * np.eye(6, dtype=np.float64)
            N = eye - J.T @ np.linalg.solve(jjt, J)
            return N @ u

        # Dynamically consistent null-space projector:
        # N^T (M u) = (I - J^T Lambda J M^-1) M u = M u - J^T Lambda (J u).
        if M is None:
            M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
            mujoco.mj_fullM(model, data, M_full)
            M = M_full[np.ix_(self._dof_ids, self._dof_ids)]
            M = 0.5 * (M + M.T)
        if lam is not None:
            return M @ u - J.T @ (lam @ (J @ u))
        M_inv_Jt = np.linalg.solve(M, J.T)
        jm_inv_jt = J @ M_inv_Jt + (self.cfg.jacobian_damping**2) * np.eye(6, dtype=np.float64)
        return M @ u - J.T @ np.linalg.solve(jm_inv_jt, J @ u)
