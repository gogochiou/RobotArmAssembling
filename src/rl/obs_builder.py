"""SE(3)-invariant, strictly no-vision observation builder for Phase 6 RL.

All Actor observations are expressed in the nominal Task Frame ``F_T`` exposed
by :class:`controllers.task_frame.TaskFrame`, normalized by fixed physical
scales and clipped to ``[-5.0, 5.0]`` (NO ``RunningMeanStd`` to eliminate
curriculum-switch variance explosions).

Tensor contract (Rev 1.2):
- ``state``   : ``(44,)`` float32 — Markovian proprioception, wrench, spring deflection,
                filtered log-stiffness ratio, padded previous action, FORGE ``F_limit``,
                and static workpiece metadata.
- ``history`` : ``(16, 12)`` float32 — sliding window of instantaneous tip wrench
                (NO second LPF), tip displacement, and exact SO(3) rotation increment.
- ``critic``  : ``(24,)`` float32 — privileged training-only state, omitted completely
                when ``include_privileged=False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from controllers.math_utils import (
    quat_error_rotvec,
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_rotate_z,
    quat_to_mat,
    quat_to_rotvec,
    rotvec_to_quat,
    swing_twist_axis,
)
from controllers.task_frame import TaskFrame
from envs.base_arm_env import Observation

_Q_Y_PI = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
_Z_UNIT = np.array([0.0, 0.0, 1.0], dtype=np.float64)

STATE_DIM = 44
HISTORY_LEN = 16
HISTORY_DIM = 12
CRITIC_DIM = 24


@dataclass
class SE3ObsConfig:
    """Fixed physical normalization scales and contact-latch parameters."""

    history_len: int = HISTORY_LEN
    clip_val: float = 5.0
    include_privileged: bool = True

    # Contact latch matching ForceDockingBase (Section 3.1).
    contact_force_threshold: float = 0.9  # [N]
    contact_debounce_steps: int = 2
    direct_drop_margin: float = 0.002  # [m] below -(expected_axial_uncertainty + margin)

    # Fixed physical normalization scales for Actor state (44-d).
    pos_scale: tuple[float, float, float] = (0.015, 0.015, 0.035)
    depth_scale: float = 0.025
    rot_scale: tuple[float, float, float] = (0.15, 0.15, 0.35)
    vel_scale: tuple[float, float, float, float, float, float] = (
        0.05,
        0.05,
        0.05,
        0.5,
        0.5,
        0.5,
    )
    wrench_scale: tuple[float, float, float, float, float, float] = (
        15.0,
        15.0,
        15.0,
        0.25,
        0.25,
        0.15,
    )
    tau_axial_scale: float = 0.15
    spring_pos_scale: tuple[float, float, float] = (0.004, 0.004, 0.003)
    spring_rot_scale: tuple[float, float, float] = (0.15, 0.15, 0.35)
    force_limit_scale: float = 20.0
    hole_depth_scale: float = 0.05

    # Fixed physical normalization scales for History (16 x 12).
    hist_dp_scale: tuple[float, float, float] = (0.001, 0.001, 0.001)
    hist_dr_scale: tuple[float, float, float] = (0.015, 0.015, 0.03)

    # Fixed physical normalization scales for Privileged Critic (24-d).
    priv_offset_scale: tuple[float, float, float, float, float, float] = (
        0.01,
        0.01,
        0.005,
        0.1,
        0.1,
        0.35,
    )
    priv_mu_scale: float = 1.0
    priv_clearance_scale: float = 0.001
    priv_chamfer_scale: float = 0.003
    priv_peak_force_scale: float = 20.0
    priv_ncon_scale: float = 20.0
    priv_q_scale: float = math.pi

    def __post_init__(self) -> None:
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}.")
        if self.clip_val <= 0.0:
            raise ValueError(f"clip_val must be positive, got {self.clip_val}.")
        if self.contact_debounce_steps < 1:
            raise ValueError(
                f"contact_debounce_steps must be >= 1, got {self.contact_debounce_steps}."
            )


def tip_quat_from_tcp(tcp_quat_W: np.ndarray) -> np.ndarray:
    """Return peg tip world orientation ``q_tip = q_tcp * q_y(pi)``."""
    return quat_normalize(quat_mul(quat_normalize(tcp_quat_W), _Q_Y_PI))


def compute_priv_pose_errors(
    tip_quat_W: np.ndarray,
    mouth_quat_W: np.ndarray,
    symmetry: int,
) -> tuple[float, float, float]:
    """Return exact decoupled ``(tilt_err_u, tilt_err_v, folded_yaw_err)`` in mouth frame."""
    q_rel = quat_mul(quat_inv(quat_normalize(mouth_quat_W)), quat_normalize(tip_quat_W))
    q_twist = swing_twist_axis(q_rel, _Z_UNIT)
    q_swing = quat_mul(q_rel, quat_inv(q_twist))
    tilt_uv = quat_to_rotvec(q_swing)[:2]

    if int(symmetry) > 0:
        R_rel = quat_to_mat(q_rel)
        yaw = math.atan2(float(R_rel[1, 0]), float(R_rel[0, 0]))
        period = (2.0 * math.pi) / int(symmetry)
        folded_yaw = ((yaw + 0.5 * period) % period) - 0.5 * period
    else:
        folded_yaw = 0.0
    return float(tilt_uv[0]), float(tilt_uv[1]), float(folded_yaw)


class SE3ObservationBuilder:
    """Builds SE(3)-invariant dict observations for Actor (44 + 16x12) and Critic (24)."""

    def __init__(self, cfg: SE3ObsConfig | None = None) -> None:
        self.cfg = cfg or SE3ObsConfig()
        self._pos_scale = np.asarray(self.cfg.pos_scale, dtype=np.float64)
        self._rot_scale = np.asarray(self.cfg.rot_scale, dtype=np.float64)
        self._vel_scale = np.asarray(self.cfg.vel_scale, dtype=np.float64)
        self._wrench_scale = np.asarray(self.cfg.wrench_scale, dtype=np.float64)
        self._spring_pos_scale = np.asarray(self.cfg.spring_pos_scale, dtype=np.float64)
        self._spring_rot_scale = np.asarray(self.cfg.spring_rot_scale, dtype=np.float64)
        self._hist_dp_scale = np.asarray(self.cfg.hist_dp_scale, dtype=np.float64)
        self._hist_dr_scale = np.asarray(self.cfg.hist_dr_scale, dtype=np.float64)
        self._priv_offset_scale = np.asarray(self.cfg.priv_offset_scale, dtype=np.float64)

        self._history = np.zeros((self.cfg.history_len, HISTORY_DIM), dtype=np.float32)
        self._prev_tip_pos_T: np.ndarray | None = None
        self._prev_tip_quat_W: np.ndarray | None = None
        self._w_contact: float | None = None
        self._is_contacted: bool = False
        self._direct_dropped: bool = False
        self._contact_count: int = 0
        self._last_d_rel: float = 0.0

    @property
    def is_contacted(self) -> bool:
        """Whether deterministic rim contact has been latched."""
        return self._is_contacted

    @property
    def w_contact(self) -> float | None:
        """Latched contact height along ``+z_T`` (``0.0`` on direct drop, ``None`` before)."""
        return self._w_contact

    @property
    def direct_dropped(self) -> bool:
        """Whether the peg passed below the drop threshold without rim contact."""
        return self._direct_dropped

    @property
    def d_rel(self) -> float:
        """Latest relative insertion depth ``max(0, w_contact - w_tip)`` [m]."""
        return self._last_d_rel

    def _clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, -self.cfg.clip_val, self.cfg.clip_val)

    def _compute_tip_kinematics_and_wrench(
        self,
        obs: Observation,
        tf: TaskFrame,
        exposed_length: float,
        wrench_source: str,
        wrench_bias_W: np.ndarray | None,
        bias_subtractor: Callable[[Observation, np.ndarray], np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        q_tcp = quat_normalize(obs.tcp_quat)
        q_tip = tip_quat_from_tcp(q_tcp)
        r_W = quat_rotate_z(q_tcp, float(exposed_length))
        p_tip_W = np.asarray(obs.tcp_pos, dtype=np.float64).reshape(3) + r_W
        p_tip_T = tf.world_to_task_pos(p_tip_W)

        tcp_vel = np.asarray(obs.tcp_vel, dtype=np.float64).reshape(6)
        v_tip_W = tcp_vel[:3] + np.cross(tcp_vel[3:], r_W)
        v_tip_T = np.concatenate(
            [tf.world_to_task_vec(v_tip_W), tf.world_to_task_vec(tcp_vel[3:])]
        )

        raw_tcp_W = np.asarray(
            obs.wrench_jac if wrench_source == "jac" else obs.wrench_ft,
            dtype=np.float64,
        ).reshape(6)
        if bias_subtractor is not None:
            w_tcp_cal = np.asarray(bias_subtractor(obs, raw_tcp_W), dtype=np.float64).reshape(6)
        elif wrench_bias_W is not None:
            # Additive post-tare residual bias expressed in world frame at TCP.
            w_tcp_cal = raw_tcp_W + np.asarray(wrench_bias_W, dtype=np.float64).reshape(6)
        else:
            w_tcp_cal = raw_tcp_W

        # Instantaneous TCP -> tip transport rotated into F_T (NO second LPF, alpha=1.0).
        w_tip_W = tf.wrench_world_tcp_to_tip_world(w_tcp_cal, q_tcp, exposed_length)
        w_tip_T = np.concatenate(
            [tf.world_to_task_vec(w_tip_W[:3]), tf.world_to_task_vec(w_tip_W[3:])]
        )
        tau_axial = tf.peg_axial_torque(w_tip_W, q_tcp)
        return p_tip_T, q_tip, v_tip_T, w_tip_T, tau_axial

    def _update_contact_latch(
        self,
        w_tip: float,
        fn: float,
        expected_axial_uncertainty: float,
    ) -> tuple[float, float]:
        w_drop_thresh = -(float(expected_axial_uncertainty) + float(self.cfg.direct_drop_margin))
        if self._w_contact is None:
            if w_tip <= w_drop_thresh:
                self._direct_dropped = True
                self._w_contact = 0.0
                self._contact_count = 0
            elif fn > self.cfg.contact_force_threshold:
                self._contact_count += 1
                if self._contact_count >= self.cfg.contact_debounce_steps:
                    self._w_contact = w_tip
                    self._is_contacted = True
            else:
                self._contact_count = 0
        d_rel = max(0.0, self._w_contact - w_tip) if self._w_contact is not None else 0.0
        self._last_d_rel = d_rel
        return d_rel, float(self._is_contacted)

    def reset_history_state(self) -> None:
        """Clear contact-latch and history state (e.g., at deployment APPROACH->RL handoff)."""
        self._history.fill(0.0)
        self._prev_tip_pos_T = None
        self._prev_tip_quat_W = None
        self._w_contact = None
        self._is_contacted = False
        self._direct_dropped = False
        self._contact_count = 0
        self._last_d_rel = 0.0

    def reset(
        self,
        obs: Observation,
        tf: TaskFrame,
        *,
        exposed_length: float,
        hole_depth: float,
        symmetry: int,
        force_limit_n: float,
        spring_deflection_T: np.ndarray,
        eff_log_k_norm: np.ndarray,
        prev_action: np.ndarray | None = None,
        expected_axial_uncertainty: float = 0.0,
        wrench_source: str = "ft",
        wrench_bias_W: np.ndarray | None = None,
        bias_subtractor: Callable[[Observation, np.ndarray], np.ndarray] | None = None,
        info: dict[str, Any] | None = None,
        friction: float = 0.75,
        clearance: float = 0.000507,
        chamfer_sum: float = 0.0015,
    ) -> dict[str, np.ndarray]:
        """Reset latch/history to the stationary initial pose and return the initial obs dict."""
        self.reset_history_state()
        return self._build(
            obs=obs,
            tf=tf,
            exposed_length=exposed_length,
            hole_depth=hole_depth,
            symmetry=symmetry,
            force_limit_n=force_limit_n,
            spring_deflection_T=spring_deflection_T,
            eff_log_k_norm=eff_log_k_norm,
            prev_action=prev_action,
            expected_axial_uncertainty=expected_axial_uncertainty,
            wrench_source=wrench_source,
            wrench_bias_W=wrench_bias_W,
            bias_subtractor=bias_subtractor,
            info=info,
            friction=friction,
            clearance=clearance,
            chamfer_sum=chamfer_sum,
            is_reset=True,
        )

    def build(
        self,
        obs: Observation,
        tf: TaskFrame,
        *,
        exposed_length: float,
        hole_depth: float,
        symmetry: int,
        force_limit_n: float,
        spring_deflection_T: np.ndarray,
        eff_log_k_norm: np.ndarray,
        prev_action: np.ndarray | None = None,
        expected_axial_uncertainty: float = 0.0,
        wrench_source: str = "ft",
        wrench_bias_W: np.ndarray | None = None,
        bias_subtractor: Callable[[Observation, np.ndarray], np.ndarray] | None = None,
        info: dict[str, Any] | None = None,
        friction: float = 0.75,
        clearance: float = 0.000507,
        chamfer_sum: float = 0.0015,
    ) -> dict[str, np.ndarray]:
        """Update latch and history buffer and return the normalized dict observation."""
        return self._build(
            obs=obs,
            tf=tf,
            exposed_length=exposed_length,
            hole_depth=hole_depth,
            symmetry=symmetry,
            force_limit_n=force_limit_n,
            spring_deflection_T=spring_deflection_T,
            eff_log_k_norm=eff_log_k_norm,
            prev_action=prev_action,
            expected_axial_uncertainty=expected_axial_uncertainty,
            wrench_source=wrench_source,
            wrench_bias_W=wrench_bias_W,
            bias_subtractor=bias_subtractor,
            info=info,
            friction=friction,
            clearance=clearance,
            chamfer_sum=chamfer_sum,
            is_reset=False,
        )

    def _build(
        self,
        *,
        obs: Observation,
        tf: TaskFrame,
        exposed_length: float,
        hole_depth: float,
        symmetry: int,
        force_limit_n: float,
        spring_deflection_T: np.ndarray,
        eff_log_k_norm: np.ndarray,
        prev_action: np.ndarray | None,
        expected_axial_uncertainty: float,
        wrench_source: str,
        wrench_bias_W: np.ndarray | None,
        bias_subtractor: Callable[[Observation, np.ndarray], np.ndarray] | None,
        info: dict[str, Any] | None,
        friction: float,
        clearance: float,
        chamfer_sum: float,
        is_reset: bool,
    ) -> dict[str, np.ndarray]:
        p_tip_T, q_tip_W, v_tip_T, w_tip_T, tau_axial = (
            self._compute_tip_kinematics_and_wrench(
                obs=obs,
                tf=tf,
                exposed_length=exposed_length,
                wrench_source=wrench_source,
                wrench_bias_W=wrench_bias_W,
                bias_subtractor=bias_subtractor,
            )
        )

        if is_reset:
            d_rel = 0.0
            contact_flag = 0.0
            self._last_d_rel = 0.0
        else:
            d_rel, contact_flag = self._update_contact_latch(
                w_tip=float(p_tip_T[2]),
                fn=float(w_tip_T[2]),
                expected_axial_uncertainty=expected_axial_uncertainty,
            )

        e_r_T = tf.world_to_task_vec(quat_error_rotvec(q_tip_W, tf.quat))

        # Normalize padded previous action (always 10-d).
        a_prev = np.zeros(10, dtype=np.float64)
        if prev_action is not None:
            pa = np.asarray(prev_action, dtype=np.float64).reshape(-1)
            n = min(pa.size, 10)
            a_prev[:n] = np.clip(pa[:n], -1.0, 1.0)

        e_ref = np.asarray(spring_deflection_T, dtype=np.float64).reshape(6)
        k_norm = np.clip(np.asarray(eff_log_k_norm, dtype=np.float64).reshape(4), -1.0, 1.0)

        state = np.concatenate(
            [
                p_tip_T / self._pos_scale,  # 3
                np.array([d_rel / self.cfg.depth_scale, contact_flag], dtype=np.float64),  # 2
                e_r_T / self._rot_scale,  # 3
                v_tip_T / self._vel_scale,  # 6
                w_tip_T / self._wrench_scale,  # 6
                np.array([tau_axial / self.cfg.tau_axial_scale], dtype=np.float64),  # 1
                e_ref[:3] / self._spring_pos_scale,  # 3
                e_ref[3:] / self._spring_rot_scale,  # 3
                k_norm,  # 4
                a_prev,  # 10
                np.array([float(force_limit_n) / self.cfg.force_limit_scale], dtype=np.float64),  # 1
                np.array(
                    [
                        float(hole_depth) / self.cfg.hole_depth_scale,
                        float(int(symmetry) > 0),
                    ],
                    dtype=np.float64,
                ),  # 2
            ]
        )
        state_f32 = self._clip(state).astype(np.float32)

        # Sliding history window (stationary initialization on reset -> zero step-0 jump).
        w_tip_norm = self._clip(w_tip_T / self._wrench_scale)
        if is_reset or self._prev_tip_pos_T is None or self._prev_tip_quat_W is None:
            row = np.zeros(HISTORY_DIM, dtype=np.float64)
            row[:6] = w_tip_norm
            self._history[:] = row.astype(np.float32)[None, :]
        else:
            dp_T = p_tip_T - self._prev_tip_pos_T
            dr_T = tf.world_to_task_vec(quat_error_rotvec(q_tip_W, self._prev_tip_quat_W))
            row = np.concatenate(
                [
                    w_tip_norm,
                    self._clip(dp_T / self._hist_dp_scale),
                    self._clip(dr_T / self._hist_dr_scale),
                ]
            )
            self._history[:-1] = self._history[1:]
            self._history[-1] = row.astype(np.float32)

        self._prev_tip_pos_T = p_tip_T.copy()
        self._prev_tip_quat_W = q_tip_W.copy()

        out: dict[str, np.ndarray] = {
            "state": state_f32,
            "history": self._history.copy(),
        }

        if self.cfg.include_privileged:
            out["critic"] = self._build_critic(
                obs=obs,
                tf=tf,
                q_tip_W=q_tip_W,
                info=info,
                symmetry=symmetry,
                friction=friction,
                clearance=clearance,
                chamfer_sum=chamfer_sum,
            )
        return out

    def _build_critic(
        self,
        *,
        obs: Observation,
        tf: TaskFrame,
        q_tip_W: np.ndarray,
        info: dict[str, Any] | None,
        symmetry: int,
        friction: float,
        clearance: float,
        chamfer_sum: float,
    ) -> np.ndarray:
        if info is None:
            raise ValueError("info dict is required when include_privileged=True.")
        tip_in_mouth = np.asarray(info["tip_in_mouth"], dtype=np.float64).reshape(3)
        offset_6d = np.asarray(info["socket_offset_6d"], dtype=np.float64).reshape(6)
        q_mouth_W = quat_normalize(quat_mul(tf.quat, rotvec_to_quat(offset_6d[3:])))
        tilt_u, tilt_v, folded_yaw = compute_priv_pose_errors(
            tip_quat_W=q_tip_W,
            mouth_quat_W=q_mouth_W,
            symmetry=symmetry,
        )
        step_peak = float(info.get("step_peak_contact_force", 0.0))
        ncon = float(info.get("ncon", 0))
        q_arm = np.asarray(obs.q, dtype=np.float64).reshape(7)

        critic = np.concatenate(
            [
                tip_in_mouth / self._pos_scale,  # 3
                np.array([tilt_u, tilt_v, folded_yaw], dtype=np.float64) / self._rot_scale,  # 3
                offset_6d / self._priv_offset_scale,  # 6
                np.array(
                    [
                        float(friction) / self.cfg.priv_mu_scale,
                        float(clearance) / self.cfg.priv_clearance_scale,
                        float(chamfer_sum) / self.cfg.priv_chamfer_scale,
                    ],
                    dtype=np.float64,
                ),  # 3
                np.array(
                    [
                        step_peak / self.cfg.priv_peak_force_scale,
                        ncon / self.cfg.priv_ncon_scale,
                    ],
                    dtype=np.float64,
                ),  # 2
                q_arm / self.cfg.priv_q_scale,  # 7
            ]
        )
        return self._clip(critic).astype(np.float32)
