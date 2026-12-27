"""Shared building blocks for coordinate-free SE(3) no-vision docking policies.

All motion, force/moment processing, spiral search, insertion depth, and seating
operate strictly inside the nominal Task Frame ``F_T = (R_T, p_T)`` exposed by
:class:`controllers.task_frame.TaskFrame`:
- ``+z_T`` points straight OUT of the hole (insertion direction is ``-z_T``).
- Tangent plane ``(u, v) = span(x_T, y_T)`` is the 2D search plane.
- Rigid-body wrench transport to peg tip + rotation into ``F_T`` happens BEFORE
  exponential low-pass filtering (Section 2.2).
- Supports ``"world_static"``, ``"body_frame"``, and 3-pose 10-parameter
  ``"multi_pose_lsq"`` online bias + payload gravity calibration (Section 2.6).
- Preserves ``_pos_ref`` property and ``_on_enter_insert(obs, tip_z=..., mouth_z=...)``
  keyword wrapper for zero-modification Phase 3 test compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand
from controllers.math_utils import (
    quat_mul,
    quat_normalize,
    quat_rotate_z,
    quat_to_mat,
    rotvec_to_quat,
    skew,
)
from controllers.task_frame import TaskFrame
from envs.base_arm_env import Observation
from planning.trajectory import MultiWaypointTrajectory, Waypoint
from policies.base import BasePolicy

WrenchSource = Literal["ft", "jac"]
TareMode = Literal["world_static", "body_frame", "multi_pose_lsq"]

_WORLD_GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)


class ArchimedeanSpiral:
    """Constant-arc-speed Archimedean spiral ``r(theta) = (pitch / 2pi) * theta``.

    Supports bounded radius bounce-reversal and continuous pitch changes via
    :meth:`set_pitch` without discontinuous radial jumps.
    """

    def __init__(
        self,
        pitch: float = 0.0015,
        speed: float = 0.0015,
        max_radius: float = 0.0095,
        center_xy: np.ndarray | None = None,
    ) -> None:
        if pitch <= 0.0:
            raise ValueError(f"pitch must be positive, got {pitch}")
        if speed <= 0.0:
            raise ValueError(f"speed must be positive, got {speed}")
        if max_radius <= 0.0:
            raise ValueError(f"max_radius must be positive, got {max_radius}")
        self._pitch = float(pitch)
        self._speed = float(speed)
        self._max_radius = float(max_radius)
        self._center_xy = (
            np.zeros(2, dtype=np.float64)
            if center_xy is None
            else np.asarray(center_xy, dtype=np.float64).reshape(2).copy()
        )
        self._theta: float = 0.0
        self._direction: float = 1.0  # +1 expanding, -1 contracting

    @property
    def pitch(self) -> float:
        return self._pitch

    @property
    def theta(self) -> float:
        return self._theta

    @property
    def direction(self) -> float:
        return self._direction

    @property
    def radius(self) -> float:
        return (self._pitch / (2.0 * math.pi)) * self._theta

    def reset(
        self,
        center_xy: np.ndarray,
        pitch: float | None = None,
    ) -> None:
        self._center_xy = np.asarray(center_xy, dtype=np.float64).reshape(2).copy()
        if pitch is not None:
            if pitch <= 0.0:
                raise ValueError(f"pitch must be positive, got {pitch}")
            self._pitch = float(pitch)
        self._theta = 0.0
        self._direction = 1.0

    def set_pitch(self, new_pitch: float) -> None:
        """Change pitch while keeping current radius ``r`` strictly continuous."""
        if new_pitch <= 0.0:
            raise ValueError(f"new_pitch must be positive, got {new_pitch}")
        new_pitch = float(new_pitch)
        if abs(new_pitch - self._pitch) < 1e-12:
            return
        self._theta *= self._pitch / new_pitch
        self._pitch = new_pitch

    def position(self) -> np.ndarray:
        """Current 2D spiral setpoint ``[u, v]``."""
        r = self.radius
        return np.array(
            [
                self._center_xy[0] + r * math.cos(self._theta),
                self._center_xy[1] + r * math.sin(self._theta),
            ],
            dtype=np.float64,
        )

    def step(self, dt: float, speed_scale: float = 1.0) -> np.ndarray:
        """Advance along the spiral at constant linear arc speed and return ``[u, v]``."""
        b = self._pitch / (2.0 * math.pi)
        r = b * self._theta
        ds_dtheta = math.hypot(r, b)
        dtheta = (self._speed * max(0.0, float(speed_scale)) * float(dt)) / max(ds_dtheta, 1e-6)
        self._theta += self._direction * dtheta

        r_next = b * self._theta
        if r_next >= self._max_radius:
            self._theta = self._max_radius / max(b, 1e-9)
            self._direction = -1.0
        elif self._theta <= 0.0:
            self._theta = 0.0
            self._direction = 1.0

        return self.position()


def build_gravity_bias_regressor(R_F: np.ndarray, gravity_world: np.ndarray = _WORLD_GRAVITY) -> np.ndarray:
    """Build the exact ``(6, 10)`` linear regressor ``A(R_F)`` from eq. (2.6).

    Parameter vector: ``theta = [b_f^F (3); b_tau_tilde^F (3); dm (1); mu^F (3)]``.
    Predicts world-frame TCP residual wrench ``[f_err^W; tau_err_tcp^W] = A(R_F) @ theta``.
    """
    A = np.zeros((6, 10), dtype=np.float64)
    A[:3, :3] = -R_F
    A[:3, 6] = gravity_world
    A[3:, 3:6] = -R_F
    A[3:, 7:10] = -skew(gravity_world) @ R_F
    return A


@dataclass
class ForceDockingConfig:
    """Shared base configuration for coordinate-free blind docking policies."""

    # Static workpiece / tool geometry (known a priori, no vision).
    peg_exposed_length: float = 0.035  # [m] TCP-to-tip distance
    hole_depth: float = 0.025  # [m] nominal insertion depth
    peg_radius: float = 0.004  # [m] nominal peg radius (used for wedging ratio)
    workpiece_symmetry: int = 0  # 0 = circular, 2 = 180-deg rect, etc.
    expected_axial_uncertainty: float = 0.0  # [m] nominal |Delta w| bound

    # Force/torque sensing, filtering & online calibration (Locked Q3).
    wrench_source: WrenchSource = "ft"
    wrench_lpf_alpha: float = 0.35
    auto_tare: bool = True
    tare_mode: TareMode = "body_frame"
    multi_pose_hover_clearance: float = 0.025  # [m] safe free-space hover for 3-pose LSQ
    multi_pose_tilt_rad: float = math.radians(20.0)  # [rad] IK-verified world X/Y tilts
    multi_pose_move_duration: float = 0.55  # [s]
    multi_pose_dwell_time: float = 0.45  # [s]

    # APPROACH stage (zero-overshoot min-jerk move to safe hover along +z_T).
    hover_clearance: float = 0.008  # [m] tip clearance above nominal hole mouth
    approach_max_lin_vel: float = 0.055  # [m/s]
    approach_min_duration: float = 0.75  # [s]
    approach_hold_time: float = 0.16  # [s] dwell for settling & free-space tare

    # TOUCH_DOWN stage (two-speed gentle descent keeping 500 Hz impact < 10 N).
    touchdown_fast_vel: float = 0.008  # [m/s] while tip > mouth_w + slow_margin
    touchdown_slow_vel: float = 0.0014  # [m/s] gentle final contact velocity
    touchdown_slow_margin: float = 0.0022  # [m] clearance above uncertainty bound to decelerate
    contact_force_threshold: float = 0.9  # [N] f_n threshold for rim contact
    contact_debounce_steps: int = 2
    drop_depth_threshold: float = 0.0010  # [m] direct drop into hole
    drop_debounce_steps: int = 2

    # Axial force admittance (adapts smoothly across Impedance, ImpedanceSE3, and DiffIK).
    k_fz_min: float = 0.00014  # [m/(N*s)] lower bound (stiff DiffIK)
    k_fz_max: float = 0.0012  # [m/(N*s)] upper bound (Impedance)
    z_admit_beta: float = 0.12  # dimensionless per-step relaxation for adaptive stiffness
    max_z_admit_down: float = 0.0013  # [m/s]
    max_z_admit_up: float = 0.0025  # [m/s]
    max_z_push_leash: float = 0.0011  # [m] bounds tip_w - w_ref during rim search/align
    max_xy_lag_leash: float = 0.0016  # [m] bounds tangent-plane spring windup
    free_drop_force_thresh: float = 0.30  # [N] f_n below this signals peg over hole
    free_drop_debounce_steps: int = 2
    hole_drop_vel: float = 0.0013  # [m/s] smooth drop speed when over hole

    # INSERT stage (3-stage speed profile + compliance-scaled adaptive w_leash).
    insert_entry_depth: float = 0.0025  # [m] chamfer clearing zone
    insert_entry_vel: float = 0.0014  # [m/s] gentle speed while clearing 45-deg chamfer
    insert_cruise_vel: float = 0.0065  # [m/s] smooth bore cruise avoiding wall stick-slip
    insert_final_vel: float = 0.0010  # [m/s] soft landing speed near hole bottom
    insert_final_zone: float = 0.0018  # [m] flat slow landing zone above hole floor
    insert_decel_margin: float = 0.0050  # [m] distance before hole floor to begin braking
    insert_force_limit: float = 5.0  # [N] axial force cap during insertion
    insert_entry_leash_force_cap: float = 2.7  # [N] adaptive w_leash force cap on chamfer entry
    insert_cruise_leash_force_cap: float = 5.5  # [N] adaptive w_leash force cap inside bore
    insert_min_z_leash: float = 0.00022  # [m] minimum adaptive w_leash (for stiff DiffIK)
    insert_xy_compliance: float = 0.0024  # [m/(N*s)] tangent compliance avoiding jamming
    insert_max_xy_vel: float = 0.0035  # [m/s]
    insert_xy_deadband: float = 0.06  # [N] low deadband so chamfer forces center the peg

    # Wedging / Jamming detection & RETRACT_RECOVER sub-state (Section 2.5).
    jam_stall_time: float = 0.45  # [s]
    jam_force_threshold: float = 3.0  # [N]
    wedge_moment_ratio: float = 1.2  # tau_uv / (peg_radius * max(fn, 0.5))
    retract_distance: float = 0.0020  # [m]
    retract_vel: float = 0.0050  # [m/s]
    retract_dwell_time: float = 0.10  # [s]
    retract_timeout: float = 0.70  # [s]
    max_retract_attempts: int = 3

    # SEATED stage.
    seated_depth_ratio: float = 0.96
    seated_force_threshold: float = 1.2  # [N]
    seated_target_force: float = 1.8  # [N]
    seated_debounce_steps: int = 3

    # Optional stiffness & passive velocity-damping profile (world vectors, task-frame stiffness).
    impedance_stiffness_approach: tuple[float, ...] | None = (600.0, 600.0, 600.0, 45.0, 45.0, 45.0)
    impedance_stiffness_contact: tuple[float, ...] | None = (1100.0, 1100.0, 1100.0, 60.0, 60.0, 45.0)
    impedance_stiffness_insert: tuple[float, ...] | None = (240.0, 240.0, 900.0, 35.0, 35.0, 40.0)
    extra_vel_damping: float = 70.0  # [N*s/m] passive translational viscosity suppressing rim snap
    extra_vel_damping_max_force: float = 4.0  # [N] per-axis clamp on passive damping wrench
    insert_cruise_damp_scale: float = 0.45  # damping ratio during straight bore cruise

    dt: float = 0.02  # [s] nominal policy step (fallback on step 0)

    def __post_init__(self) -> None:
        if self.tare_mode not in ("world_static", "body_frame", "multi_pose_lsq"):
            raise ValueError(
                f"tare_mode must be 'world_static', 'body_frame', or 'multi_pose_lsq', got {self.tare_mode!r}."
            )


class ForceDockingBase(BasePolicy):
    """Shared base class for coordinate-free SE(3) blind force-feedback docking policies."""

    def __init__(self, cfg: ForceDockingConfig) -> None:
        self.cfg = cfg
        self._state: str = "APPROACH"
        self._initialized: bool = False

        self._tf: TaskFrame = TaskFrame(np.zeros(3, dtype=np.float64))
        self._q_target: np.ndarray = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        self._q_cmd: np.ndarray = self._q_target.copy()
        self._nominal_hole_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self._approach_traj: MultiWaypointTrajectory | None = None
        self._t0: float = 0.0
        self._prev_time: float = 0.0

        self._tip_ref_T: np.ndarray = np.zeros(3, dtype=np.float64)
        self._contact_w: float | None = None

        # Wrench LPF (in Task Frame at peg tip) & online calibration state.
        self._wrench_filt: np.ndarray = np.zeros(6, dtype=np.float64)
        self._wrench_initialized: bool = False
        self._tare_samples: list[np.ndarray] = []
        self._tare_rots: list[np.ndarray] = []
        self._wrench_bias: np.ndarray = np.zeros(6, dtype=np.float64)
        self._bias_f_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._bias_tau_tilde_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._lsq_samples: list[list[tuple[np.ndarray, np.ndarray]]] = [[], [], []]
        self._cal_theta: np.ndarray | None = None
        self._tare_done: bool = False

        # Adaptive effective axial compliance estimate C_n = (tip_w - w_ref) / fn [m/N].
        self._cz_est: float = 0.0004

        # Debounce counters.
        self._contact_count: int = 0
        self._drop_count: int = 0
        self._free_drop_count: int = 0
        self._seated_count: int = 0

        # Wedging / RETRACT_RECOVER state.
        self._wedge_best_depth: float = 0.0
        self._wedge_stall_time: float = 0.0
        self._retract_attempts: int = 0
        self._retract_target_w: float = 0.0
        self._retract_dwell: float = 0.0
        self._retract_elapsed: float = 0.0

    @property
    def state(self) -> str:
        """Current finite-state-machine phase."""
        return self._state

    @property
    def is_seated(self) -> bool:
        """Whether the policy has reached the ``SEATED`` state."""
        return self._state == "SEATED"

    @property
    def cal_theta(self) -> np.ndarray | None:
        """Estimated 10-parameter calibration vector ``[b_f^F; b_tau_tilde^F; dm; mu^F]``."""
        return None if self._cal_theta is None else self._cal_theta.copy()

    @property
    def _pos_ref(self) -> np.ndarray:
        """Backward-compatible world-frame TCP reference synced with ``_tip_ref_T``."""
        return self._tip_pivot_pos()

    @_pos_ref.setter
    def _pos_ref(self, tcp_pos_W: np.ndarray) -> None:
        p_tip_W = self._tf.tip_pos_world(tcp_pos_W, self._q_cmd, self.cfg.peg_exposed_length)
        self._tip_ref_T = self._tf.world_to_task_pos(p_tip_W)

    @property
    def _contact_z(self) -> float:
        """Backward-compatible alias exposing contact height along ``+z_T``."""
        return float(self._nominal_hole_pos[2]) if self._contact_w is None else float(self._contact_w)

    @_contact_z.setter
    def _contact_z(self, val: float) -> None:
        self._contact_w = float(val)

    def _compliance_offset(self) -> np.ndarray:
        return np.array([0.0, 0.0, float(self.cfg.peg_exposed_length)], dtype=np.float64)

    def _tip_pivot_pos(self, quat: np.ndarray | None = None) -> np.ndarray:
        q_use = self._q_cmd if quat is None else quat_normalize(quat)
        return self._tf.tip_pivot_tcp_pos(
            self._tip_ref_T, q_use, self.cfg.peg_exposed_length
        )

    def _make_cmd(
        self,
        *,
        pos: np.ndarray,
        quat: np.ndarray,
        vel: np.ndarray | None = None,
        wrench: np.ndarray | None = None,
        stiffness: tuple[float, ...] | None = None,
    ) -> ActionCommand:
        return ActionCommand(
            mode="pose",
            pos=pos,
            quat=quat,
            vel=vel,
            wrench=wrench,
            stiffness=self._stiffness_array(stiffness),
            task_quat=self._tf.quat,
            compliance_offset_local=self._compliance_offset(),
        )

    def _raw_wrench(self, obs: Observation) -> np.ndarray:
        if self.cfg.wrench_source == "jac":
            return np.asarray(obs.wrench_jac, dtype=np.float64)
        return np.asarray(obs.wrench_ft, dtype=np.float64)

    def _subtract_calibration(self, obs: Observation, raw_tcp_W: np.ndarray) -> np.ndarray:
        if not self.cfg.auto_tare:
            return raw_tcp_W
        if self.cfg.tare_mode == "multi_pose_lsq" and self._cal_theta is not None:
            R_F = quat_to_mat(obs.tcp_quat)
            return raw_tcp_W - (build_gravity_bias_regressor(R_F) @ self._cal_theta)
        if self.cfg.tare_mode == "body_frame" and self._tare_done:
            R_F = quat_to_mat(obs.tcp_quat)
            bias_W = np.concatenate(
                [R_F @ self._bias_f_local, R_F @ self._bias_tau_tilde_local]
            )
            return raw_tcp_W - bias_W
        if self.cfg.tare_mode == "world_static" and self._tare_done:
            return raw_tcp_W - self._wrench_bias
        return raw_tcp_W

    def _update_wrench(self, obs: Observation) -> np.ndarray:
        """Subtract calibration, transport to peg tip in ``F_T``, then apply LPF (Sec 2.2)."""
        w_tcp_cal = self._subtract_calibration(obs, self._raw_wrench(obs))
        raw_tip_T = self._tf.wrench_world_tcp_to_tip_task(
            w_tcp_cal, obs.tcp_quat, self.cfg.peg_exposed_length
        )
        alpha = float(np.clip(self.cfg.wrench_lpf_alpha, 0.01, 1.0))
        if not self._wrench_initialized:
            self._wrench_filt = raw_tip_T.copy()
            self._wrench_initialized = True
        else:
            self._wrench_filt = alpha * raw_tip_T + (1.0 - alpha) * self._wrench_filt
        return self._wrench_filt

    def _step_dt(self, obs: Observation) -> float:
        dt = float(obs.time - self._prev_time)
        self._prev_time = float(obs.time)
        if dt <= 1e-6 or dt > 0.2:
            return float(self.cfg.dt)
        return dt

    def _estimate_tip_pos_world(self, obs: Observation) -> np.ndarray:
        return self._tf.tip_pos_world(
            obs.tcp_pos, obs.tcp_quat, self.cfg.peg_exposed_length
        )

    def _estimate_tip_pos_task(self, obs: Observation) -> np.ndarray:
        return self._tf.world_to_task_pos(self._estimate_tip_pos_world(obs))

    def _estimate_tip_vel_task(self, obs: Observation) -> np.ndarray:
        r_W = quat_rotate_z(quat_normalize(obs.tcp_quat), self.cfg.peg_exposed_length)
        v_tip_W = obs.tcp_vel[:3] + np.cross(obs.tcp_vel[3:], r_W)
        return self._tf.world_to_task_vec(v_tip_W)

    def _est_depth(self, tip_w: float) -> float:
        w_ref0 = self._contact_w if self._contact_w is not None else 0.0
        return max(0.0, w_ref0 - tip_w)

    def _update_compliance_estimate(
        self,
        tip_w: float,
        fn: float,
        *,
        active_w_leash: float | None = None,
        allow_downward_update: bool = True,
    ) -> float:
        """Online estimate of effective axial compliance ``C_n = (tip_w - w_ref) / fn``.

        Guards against compliance starvation latch (e.g., rotational rim contact or
        post-reset ``w_deflect ~ 0`` crushing ``_cz_est`` below true compliance):
        - Ignores downward measurements when ``w_deflect <= 5e-5 m`` or when
          ``allow_downward_update`` is ``False``.
        - Recovers upward when ``w_deflect`` is pegged at ``>= 0.85 * active_w_leash``
          while measured axial force remains ``0.10 < fn < 1.0 N``.
        """
        w_deflect = max(0.0, tip_w - float(self._tip_ref_T[2]))
        if allow_downward_update and fn > 1.0 and w_deflect > 5e-5:
            cz_meas = w_deflect / fn
            self._cz_est = 0.20 * cz_meas + 0.80 * self._cz_est
        elif (
            active_w_leash is not None
            and w_deflect >= 0.85 * active_w_leash
            and 0.10 < fn < 1.0
        ):
            cz_meas = w_deflect / max(fn, 0.2)
            if cz_meas > self._cz_est:
                self._cz_est = 0.20 * cz_meas + 0.80 * self._cz_est
        k_fz = (self.cfg.z_admit_beta * self._cz_est) / max(self.cfg.dt, 1e-3)
        return float(np.clip(k_fz, self.cfg.k_fz_min, self.cfg.k_fz_max))

    def _adaptive_z_leash(self, base_leash: float, force_cap: float) -> float:
        """Scale axial leash by online compliance ``C_n`` so stiff position servos cap force too."""
        return float(
            np.clip(
                force_cap * self._cz_est,
                self.cfg.insert_min_z_leash,
                base_leash,
            )
        )

    @staticmethod
    def _stiffness_array(vals: tuple[float, ...] | None) -> np.ndarray | None:
        if vals is None:
            return None
        return np.asarray(vals, dtype=np.float64)

    def _damping_wrench(self, obs: Observation, scale: float = 1.0) -> np.ndarray | None:
        gain = self.cfg.extra_vel_damping * scale
        if gain <= 0.0:
            return None
        f_damp = np.clip(
            -gain * obs.tcp_vel[:3],
            -self.cfg.extra_vel_damping_max_force,
            self.cfg.extra_vel_damping_max_force,
        )
        return np.array([f_damp[0], f_damp[1], f_damp[2], 0.0, 0.0, 0.0], dtype=np.float64)

    def _on_reset(self, obs: Observation) -> None:
        """Optional subclass hook invoked at the end of :meth:`reset`."""

    def _on_enter_contact(self, obs: Observation, tip_w: float) -> None:
        """Optional subclass hook invoked when ``TOUCH_DOWN`` detects rim contact."""

    def _on_enter_insert(
        self,
        obs: Observation,
        tip_w: float | None = None,
        mouth_w: float | None = None,
        *,
        tip_z: float | None = None,
        mouth_z: float | None = None,
    ) -> None:
        """Optional subclass hook invoked on transition into ``INSERT``.

        Supports both task-frame ``(tip_w, mouth_w)`` and legacy Phase 3 keyword
        arguments ``(tip_z=..., mouth_z=...)``.
        """
        _ = (obs, tip_w, mouth_w, tip_z, mouth_z)

    def _reset_wedge_state(self, est_depth: float) -> None:
        self._wedge_best_depth = est_depth
        self._wedge_stall_time = 0.0
        self._retract_attempts = 0
        self._retract_dwell = 0.0
        self._retract_elapsed = 0.0

    def reset(self, obs: Observation) -> None:
        if obs.nominal_hole_pos is None:
            raise ValueError(
                f"{type(self).__name__} requires obs.nominal_hole_pos (use AssemblyEnv)."
            )

        hole_quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if obs.nominal_hole_quat is None
            else np.asarray(obs.nominal_hole_quat, dtype=np.float64)
        )
        self._tf = TaskFrame(obs.nominal_hole_pos, hole_quat)
        self._nominal_hole_pos = self._tf.pos
        self._q_target = self._tf.target_tcp_quat
        self._q_cmd = self._q_target.copy()

        self._state = "APPROACH"
        self._initialized = True
        self._t0 = float(obs.time)
        self._prev_time = float(obs.time)

        L_exp = self.cfg.peg_exposed_length
        p_hover = self._tf.hover_tcp_pos(L_exp, self.cfg.hover_clearance)

        if self.cfg.auto_tare and self.cfg.tare_mode == "multi_pose_lsq":
            # 3 IK-verified free-space orientations at safe hover >= 25 mm above mouth.
            h_cal = max(self.cfg.multi_pose_hover_clearance, self.cfg.hover_clearance)
            tip_cal_T = np.array([0.0, 0.0, h_cal], dtype=np.float64)
            tilt = float(self.cfg.multi_pose_tilt_rad)
            q_cal_0 = self._q_target.copy()
            q_cal_1 = quat_normalize(
                quat_mul(rotvec_to_quat(np.array([tilt, 0.0, 0.0])), self._q_target)
            )
            q_cal_2 = quat_normalize(
                quat_mul(rotvec_to_quat(np.array([0.0, tilt, 0.0])), self._q_target)
            )
            move_dur = float(self.cfg.multi_pose_move_duration)
            dwell = float(self.cfg.multi_pose_dwell_time)
            waypoints = [
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_0, L_exp),
                    quat=q_cal_0,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_1, L_exp),
                    quat=q_cal_1,
                    duration=move_dur,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_2, L_exp),
                    quat=q_cal_2,
                    duration=move_dur,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=p_hover,
                    quat=self._q_target,
                    duration=move_dur,
                    hold_time=self.cfg.approach_hold_time,
                ),
            ]
        else:
            waypoints = [
                Waypoint(
                    pos=p_hover,
                    quat=self._q_target,
                    hold_time=self.cfg.approach_hold_time,
                )
            ]

        self._approach_traj = MultiWaypointTrajectory(
            start_pos=obs.tcp_pos,
            start_quat=obs.tcp_quat,
            waypoints=waypoints,
            max_lin_vel=self.cfg.approach_max_lin_vel,
            min_segment_duration=self.cfg.approach_min_duration,
        )

        self._tip_ref_T = self._estimate_tip_pos_task(obs)
        self._contact_w = None

        self._wrench_filt = np.zeros(6, dtype=np.float64)
        self._wrench_initialized = False
        self._tare_samples = []
        self._tare_rots = []
        self._wrench_bias = np.zeros(6, dtype=np.float64)
        self._bias_f_local = np.zeros(3, dtype=np.float64)
        self._bias_tau_tilde_local = np.zeros(3, dtype=np.float64)
        self._lsq_samples = [[], [], []]
        self._cal_theta = None
        self._tare_done = False

        self._cz_est = 0.0004
        self._contact_count = 0
        self._drop_count = 0
        self._free_drop_count = 0
        self._seated_count = 0
        self._reset_wedge_state(0.0)
        self._on_reset(obs)

    def _finalize_calibration(self) -> None:
        if not self.cfg.auto_tare or self._tare_done:
            return
        if self.cfg.tare_mode == "multi_pose_lsq":
            A_blocks: list[np.ndarray] = []
            b_blocks: list[np.ndarray] = []
            for pose_samples in self._lsq_samples:
                if not pose_samples:
                    continue
                R_mean_sum = np.zeros((3, 3), dtype=np.float64)
                w_sum = np.zeros(6, dtype=np.float64)
                for R_k, w_k in pose_samples:
                    R_mean_sum += R_k
                    w_sum += w_k
                n = float(len(pose_samples))
                w_avg = w_sum / n
                # Project mean rotation back onto SO(3) via SVD polar factor.
                U, _, Vt = np.linalg.svd(R_mean_sum / n)
                R_avg = U @ Vt
                if float(np.linalg.det(R_avg)) < 0.0:
                    U[:, -1] *= -1.0
                    R_avg = U @ Vt
                A_blocks.append(build_gravity_bias_regressor(R_avg))
                b_blocks.append(w_avg)
            if len(A_blocks) == 3:
                A = np.vstack(A_blocks)
                b = np.concatenate(b_blocks)
                theta, *_ = np.linalg.lstsq(A, b, rcond=None)
                self._cal_theta = theta.astype(np.float64)
                self._wrench_filt = np.zeros(6, dtype=np.float64)
                self._wrench_initialized = False
                self._tare_done = True
                return
            # Fallback to single-pose body_frame if fewer than 3 pose dwells were captured.
            if A_blocks:
                self._tare_samples = [w for ps in self._lsq_samples for _, w in ps]
                self._tare_rots = [R for ps in self._lsq_samples for R, _ in ps]

        if not self._tare_samples:
            return
        mean_w = np.mean(self._tare_samples, axis=0)
        if self.cfg.tare_mode == "world_static":
            self._wrench_bias = mean_w
        else:
            R_sum = np.sum(self._tare_rots, axis=0)
            U, _, Vt = np.linalg.svd(R_sum)
            R_0 = U @ Vt
            if float(np.linalg.det(R_0)) < 0.0:
                U[:, -1] *= -1.0
                R_0 = U @ Vt
            self._bias_f_local = R_0.T @ mean_w[:3]
            self._bias_tau_tilde_local = R_0.T @ mean_w[3:]
        self._wrench_filt = np.zeros(6, dtype=np.float64)
        self._wrench_initialized = False
        self._tare_done = True

    def _step_approach(self, obs: Observation) -> ActionCommand:
        assert self._approach_traj is not None
        t_rel = float(obs.time - self._t0)
        sample = self._approach_traj.sample(t_rel)

        # Collect free-space wrench samples during hover dwell(s).
        if self.cfg.auto_tare and not self._tare_done:
            if self.cfg.tare_mode == "multi_pose_lsq" and sample.segment_idx < 3:
                _, t_move_end, t_end = self._approach_traj.segment_timing(sample.segment_idx)
                hold_time = t_end - t_move_end
                if t_rel >= t_move_end + 0.35 * hold_time:
                    self._lsq_samples[sample.segment_idx].append(
                        (quat_to_mat(obs.tcp_quat), self._raw_wrench(obs).copy())
                    )
            elif self.cfg.tare_mode != "multi_pose_lsq":
                t_move_end = self._approach_traj.total_duration - self.cfg.approach_hold_time
                if t_rel >= t_move_end + 0.3 * self.cfg.approach_hold_time:
                    self._tare_samples.append(self._raw_wrench(obs).copy())
                    self._tare_rots.append(quat_to_mat(obs.tcp_quat))

        if sample.finished:
            self._finalize_calibration()
            tip_T = self._estimate_tip_pos_task(obs)
            self._tip_ref_T = np.array([0.0, 0.0, float(tip_T[2])], dtype=np.float64)
            self._q_cmd = self._q_target.copy()
            self._contact_count = 0
            self._drop_count = 0
            self._state = "TOUCH_DOWN"
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

        return self._make_cmd(
            pos=sample.pos,
            quat=sample.quat,
            vel=sample.vel,
            stiffness=self.cfg.impedance_stiffness_approach,
        )

    def _step_touchdown(
        self,
        obs: Observation,
        fn: float,
        tip_w: float,
        dt: float,
        contact_state: str,
        quat: np.ndarray | None = None,
    ) -> ActionCommand:
        q_use = self._q_target.copy() if quat is None else quat_normalize(quat)
        self._q_cmd = q_use.copy()
        w_drop_thresh = -(self.cfg.expected_axial_uncertainty + self.cfg.drop_depth_threshold)

        if tip_w < w_drop_thresh:
            self._drop_count += 1
        else:
            self._drop_count = 0

        if fn > self.cfg.contact_force_threshold:
            self._contact_count += 1
        else:
            self._contact_count = 0

        if self._drop_count >= self.cfg.drop_debounce_steps:
            self._contact_w = None
            self._tip_ref_T = self._estimate_tip_pos_task(obs)
            self._seated_count = 0
            self._reset_wedge_state(max(0.0, -tip_w))
            self._on_enter_insert(obs, tip_w, 0.0)
            self._state = "INSERT"
        elif self._contact_count >= self.cfg.contact_debounce_steps:
            self._contact_w = tip_w
            self._tip_ref_T = self._estimate_tip_pos_task(obs)
            self._drop_count = 0
            self._free_drop_count = 0
            self._on_enter_contact(obs, tip_w)
            self._state = contact_state
        else:
            self._tip_ref_T[0] = 0.0
            self._tip_ref_T[1] = 0.0
            clearance = tip_w - self.cfg.expected_axial_uncertainty
            v_down = (
                self.cfg.touchdown_fast_vel
                if clearance > self.cfg.touchdown_slow_margin
                else self.cfg.touchdown_slow_vel
            )
            if self._contact_count == 0:
                self._tip_ref_T[2] -= v_down * dt

        return self._make_cmd(
            pos=self._tip_pivot_pos(),
            quat=self._q_cmd.copy(),
            stiffness=self.cfg.impedance_stiffness_contact,
        )

    def _step_axial_contact_admittance(
        self,
        tip_w: float,
        fn: float,
        target_force: float,
        over_hole: bool,
        dt: float,
        *,
        allow_downward_update: bool = True,
    ) -> None:
        """Update ``self._tip_ref_T[2]`` with compliance-adapted axial force admittance & leash."""
        force_cap = max(2.5, 2.2 * target_force)
        prev_w_leash = self._adaptive_z_leash(self.cfg.max_z_push_leash, force_cap=force_cap)
        k_fz = self._update_compliance_estimate(
            tip_w,
            fn,
            active_w_leash=prev_w_leash,
            allow_downward_update=allow_downward_update,
        )
        if over_hole:
            vn_ref = -self.cfg.hole_drop_vel
        else:
            vn_ref = float(
                np.clip(
                    k_fz * (fn - target_force),
                    -self.cfg.max_z_admit_down,
                    self.cfg.max_z_admit_up,
                )
            )
        self._tip_ref_T[2] += vn_ref * dt
        w_leash = self._adaptive_z_leash(self.cfg.max_z_push_leash, force_cap=force_cap)
        self._tip_ref_T[2] = max(float(self._tip_ref_T[2]), tip_w - w_leash)

    def _step_retract_recover(
        self,
        obs: Observation,
        tip_T: np.ndarray,
        fn: float,
        dt: float,
    ) -> ActionCommand:
        """Retract slightly along ``+z_T`` to break two-point wedging/jamming, then resume INSERT."""
        _ = fn
        self._retract_elapsed += dt
        if tip_T[2] < self._retract_target_w - 0.0002 and self._retract_elapsed < self.cfg.retract_timeout:
            self._tip_ref_T[2] = min(
                float(self._tip_ref_T[2]) + self.cfg.retract_vel * dt,
                self._retract_target_w,
            )
            self._retract_dwell = 0.0
        else:
            self._retract_dwell += dt
            if self._retract_dwell >= self.cfg.retract_dwell_time or self._retract_elapsed >= self.cfg.retract_timeout:
                self._tip_ref_T = tip_T.copy()
                self._wedge_stall_time = 0.0
                self._retract_dwell = 0.0
                self._retract_elapsed = 0.0
                self._state = "INSERT"

        return self._make_cmd(
            pos=self._tip_pivot_pos(),
            quat=self._q_cmd.copy(),
            wrench=self._damping_wrench(obs, scale=0.5),
            stiffness=self.cfg.impedance_stiffness_insert,
        )

    def _step_insert_core(
        self,
        obs: Observation,
        fu: float,
        fv: float,
        fn: float,
        tip_T: np.ndarray,
        dt: float,
        extra_uv_vel: tuple[float, float] = (0.0, 0.0),
        quat: np.ndarray | None = None,
        tu_tip: float = 0.0,
        tv_tip: float = 0.0,
        allow_retract: bool = True,
    ) -> ActionCommand:
        """Shared 3-stage task-frame insertion with wedging recovery & SEATED attitude hold."""
        tip_w = float(tip_T[2])
        est_depth = self._est_depth(tip_w)
        rem_depth = self.cfg.hole_depth - est_depth
        q_cmd = self._q_cmd.copy() if quat is None else quat_normalize(quat)
        self._q_cmd = q_cmd.copy()

        # Check SEATED (supports both contact-referenced and positive-Δw direct-drop cases).
        vn_actual = float(self._estimate_tip_vel_task(obs)[2])
        nominal_seated = (
            est_depth >= self.cfg.seated_depth_ratio * self.cfg.hole_depth
            and fn >= self.cfg.seated_force_threshold
        )
        pos_dw_direct_seated = (
            self._contact_w is None
            and self.cfg.expected_axial_uncertainty > 0.0
            and est_depth
            >= self.cfg.seated_depth_ratio * self.cfg.hole_depth
            - self.cfg.expected_axial_uncertainty
            and fn >= self.cfg.seated_force_threshold
            and abs(vn_actual) < 0.0005
        )
        if nominal_seated or pos_dw_direct_seated:
            self._seated_count += 1
        else:
            self._seated_count = 0

        if self._seated_count >= self.cfg.seated_debounce_steps:
            self._tip_ref_T[0] = float(tip_T[0])
            self._tip_ref_T[1] = float(tip_T[1])
            self._state = "SEATED"
            # Hold converged aligned orientation q_cmd (NEVER snap back to _q_target!).
            return self._make_cmd(
                pos=self._tip_pivot_pos(self._q_cmd),
                quat=self._q_cmd.copy(),
                stiffness=self.cfg.impedance_stiffness_insert,
            )

        # Wedging / Jamming detection inside bore (excludes shallow lip & bottom floor).
        if allow_retract:
            if est_depth > self._wedge_best_depth + 0.0002:
                self._wedge_best_depth = est_depth
                self._wedge_stall_time = 0.0
            elif est_depth >= 0.0015 and rem_depth > 0.0020 and fn > self.cfg.jam_force_threshold:
                tau_uv = math.hypot(tu_tip, tv_tip)
                wedge_ratio = tau_uv / (max(self.cfg.peg_radius, 1e-4) * max(fn, 0.5))
                if wedge_ratio > self.cfg.wedge_moment_ratio:
                    self._wedge_stall_time += dt
                else:
                    self._wedge_stall_time = max(0.0, self._wedge_stall_time - dt)
            else:
                self._wedge_stall_time = 0.0

            if (
                self._wedge_stall_time >= self.cfg.jam_stall_time
                and self._retract_attempts < self.cfg.max_retract_attempts
            ):
                self._retract_attempts += 1
                self._retract_target_w = tip_w + self.cfg.retract_distance
                self._retract_dwell = 0.0
                self._retract_elapsed = 0.0
                self._wedge_stall_time = 0.0
                self._tip_ref_T = tip_T.copy()
                self._state = "RETRACT_RECOVER"
                return self._make_cmd(
                    pos=self._tip_pivot_pos(),
                    quat=self._q_cmd.copy(),
                    wrench=self._damping_wrench(obs, scale=0.5),
                    stiffness=self.cfg.impedance_stiffness_insert,
                )

        # Tangent-plane lateral force compliance + optional chamfer-entry assist.
        vu = float(extra_uv_vel[0])
        vv = float(extra_uv_vel[1])
        f_uv_norm = math.hypot(fu, fv)
        if f_uv_norm > self.cfg.insert_xy_deadband:
            scale = (f_uv_norm - self.cfg.insert_xy_deadband) / f_uv_norm
            vu += self.cfg.insert_xy_compliance * fu * scale
            vv += self.cfg.insert_xy_compliance * fv * scale

        v_norm = math.hypot(vu, vv)
        if v_norm > self.cfg.insert_max_xy_vel:
            vu *= self.cfg.insert_max_xy_vel / v_norm
            vv *= self.cfg.insert_max_xy_vel / v_norm
        self._tip_ref_T[0] += vu * dt
        self._tip_ref_T[1] += vv * dt

        # 3-stage depth-scheduled speed + compliance-scaled adaptive w_leash.
        if est_depth < self.cfg.insert_entry_depth:
            v_down = self.cfg.insert_entry_vel
            w_leash = self._adaptive_z_leash(0.0020, self.cfg.insert_entry_leash_force_cap)
        elif rem_depth <= self.cfg.insert_final_zone:
            v_down = self.cfg.insert_final_vel
            w_leash = self._adaptive_z_leash(0.0035, self.cfg.insert_entry_leash_force_cap)
        elif rem_depth < self.cfg.insert_decel_margin:
            span = max(self.cfg.insert_decel_margin - self.cfg.insert_final_zone, 1e-6)
            frac = (rem_depth - self.cfg.insert_final_zone) / span
            v_down = self.cfg.insert_final_vel + frac * (
                self.cfg.insert_cruise_vel - self.cfg.insert_final_vel
            )
            w_leash = self._adaptive_z_leash(0.0060, self.cfg.insert_cruise_leash_force_cap)
        else:
            v_down = self.cfg.insert_cruise_vel
            w_leash = self._adaptive_z_leash(0.0060, self.cfg.insert_cruise_leash_force_cap)

        k_fz = self._update_compliance_estimate(tip_w, fn, active_w_leash=w_leash)
        near_bottom_underforce = (
            est_depth >= self.cfg.seated_depth_ratio * self.cfg.hole_depth
            and fn < self.cfg.seated_target_force
            and tip_w - float(self._tip_ref_T[2]) < 0.0035
        )
        if fn > self.cfg.insert_force_limit:
            vn_ref = float(
                np.clip(
                    k_fz * (fn - self.cfg.insert_force_limit),
                    -self.cfg.insert_final_vel,
                    self.cfg.max_z_admit_up,
                )
            )
        elif near_bottom_underforce:
            # Prevent w_leash deadlock below seated_force_threshold at hole floor.
            vn_ref = -self.cfg.insert_final_vel
        elif tip_w - float(self._tip_ref_T[2]) > w_leash:
            vn_ref = 0.0
        else:
            vn_ref = -v_down

        self._tip_ref_T[2] += vn_ref * dt
        eff_leash = max(w_leash, 0.0035) if near_bottom_underforce else w_leash
        min_w_leash = tip_w - eff_leash
        min_w_floor = -(self.cfg.hole_depth + self.cfg.expected_axial_uncertainty + 0.008)
        self._tip_ref_T[2] = max(float(self._tip_ref_T[2]), min_w_leash, min_w_floor)

        damp_scale = (
            1.0 if est_depth < self.cfg.insert_entry_depth else self.cfg.insert_cruise_damp_scale
        )
        return self._make_cmd(
            pos=self._tip_pivot_pos(self._q_cmd),
            quat=self._q_cmd.copy(),
            wrench=self._damping_wrench(obs, scale=damp_scale),
            stiffness=self.cfg.impedance_stiffness_insert,
        )

    def _step_seated(self, obs: Observation, fn: float, dt: float) -> ActionCommand:
        tip_w = float(self._estimate_tip_pos_task(obs)[2])
        k_fz = self._update_compliance_estimate(tip_w, fn)
        vn_ref = float(
            np.clip(
                k_fz * (fn - self.cfg.seated_target_force),
                -0.0015,
                0.0020,
            )
        )
        self._tip_ref_T[2] += vn_ref * dt
        # Hold converged aligned orientation q_cmd (NEVER snap back to _q_target!).
        return self._make_cmd(
            pos=self._tip_pivot_pos(self._q_cmd),
            quat=self._q_cmd.copy(),
            stiffness=self.cfg.impedance_stiffness_insert,
        )
