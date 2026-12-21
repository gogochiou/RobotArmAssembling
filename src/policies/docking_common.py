"""Shared building blocks for pure force-feedback (no-vision) docking policies.

Provides:
- :class:`ArchimedeanSpiral`: constant-arc-speed 2D spiral generator with smooth
  radius-preserving pitch transitions and boundary reversal.
- :class:`ForceDockingConfig`: unified configuration dataclass covering static
  tool geometry, 6D wrench LPF/auto-tare, zero-overshoot approach, two-speed
  soft touchdown, online compliance-scaled axial admittance & leash, 3-stage
  insertion, and gentle seating.
- :class:`ForceDockingBase`: reusable :class:`BasePolicy` base class so concrete
  docking algorithms (spiral search, admittance docking, future hybrid/RL
  policies) only implement their core contact-alignment law.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand
from controllers.math_utils import quat_rotate_z
from envs.base_arm_env import Observation
from planning.trajectory import MultiWaypointTrajectory, Waypoint
from policies.base import BasePolicy

WrenchSource = Literal["ft", "jac"]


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
        """Current 2D spiral setpoint ``[x, y]``."""
        r = self.radius
        return np.array(
            [
                self._center_xy[0] + r * math.cos(self._theta),
                self._center_xy[1] + r * math.sin(self._theta),
            ],
            dtype=np.float64,
        )

    def step(self, dt: float, speed_scale: float = 1.0) -> np.ndarray:
        """Advance along the spiral at constant linear arc speed and return ``[x, y]``."""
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


@dataclass
class ForceDockingConfig:
    """Shared base configuration for pure force-feedback blind docking policies."""

    # Static workpiece / tool geometry (known a priori, no vision).
    peg_exposed_length: float = 0.035  # [m] TCP-to-tip distance
    hole_depth: float = 0.025  # [m] nominal insertion depth

    # Force/torque sensing & filtering.
    wrench_source: WrenchSource = "ft"
    wrench_lpf_alpha: float = 0.35
    auto_tare: bool = True

    # APPROACH stage (zero-overshoot min-jerk move to safe hover above nominal hole).
    hover_clearance: float = 0.008  # [m] tip clearance above nominal hole mouth
    approach_max_lin_vel: float = 0.055  # [m/s]
    approach_min_duration: float = 0.75  # [s]
    approach_hold_time: float = 0.16  # [s] dwell for settling & free-space tare

    # TOUCH_DOWN stage (two-speed gentle descent keeping 500 Hz impact < 10 N).
    touchdown_fast_vel: float = 0.008  # [m/s] while tip > mouth_z + slow_margin
    touchdown_slow_vel: float = 0.0014  # [m/s] gentle final contact velocity
    touchdown_slow_margin: float = 0.0022  # [m] height above nominal mouth to decelerate
    contact_force_threshold: float = 0.9  # [N] Fz threshold for rim contact
    contact_debounce_steps: int = 2
    drop_depth_threshold: float = 0.0010  # [m] direct drop into hole
    drop_debounce_steps: int = 2

    # Axial force admittance (adapts smoothly across Impedance and DiffIK stiffnesses).
    k_fz_min: float = 0.00014  # [m/(N*s)] lower bound (stiff DiffIK)
    k_fz_max: float = 0.0012  # [m/(N*s)] upper bound (Impedance)
    z_admit_beta: float = 0.12  # dimensionless per-step relaxation for adaptive stiffness
    max_z_admit_down: float = 0.0013  # [m/s]
    max_z_admit_up: float = 0.0025  # [m/s]
    max_z_push_leash: float = 0.0011  # [m] bounds tcp_z - z_ref during rim search/align
    max_xy_lag_leash: float = 0.0016  # [m] bounds horizontal spring windup
    free_drop_force_thresh: float = 0.30  # [N] Fz below this signals peg over hole
    free_drop_debounce_steps: int = 2
    hole_drop_vel: float = 0.0013  # [m/s] smooth drop speed when over hole

    # INSERT stage (3-stage speed profile + compliance-scaled adaptive z_leash).
    insert_entry_depth: float = 0.0025  # [m] chamfer clearing zone
    insert_entry_vel: float = 0.0018  # [m/s] gentle speed while clearing 45-deg chamfer
    insert_cruise_vel: float = 0.0065  # [m/s] smooth bore cruise avoiding wall stick-slip
    insert_final_vel: float = 0.0010  # [m/s] soft landing speed near hole bottom
    insert_final_zone: float = 0.0018  # [m] flat slow landing zone above hole floor
    insert_decel_margin: float = 0.0050  # [m] distance before hole floor to begin braking
    insert_force_limit: float = 5.0  # [N] axial force cap during insertion
    insert_entry_leash_force_cap: float = 3.2  # [N] adaptive z_leash force cap on chamfer entry
    insert_cruise_leash_force_cap: float = 5.5  # [N] adaptive z_leash force cap inside bore
    insert_min_z_leash: float = 0.00022  # [m] minimum adaptive z_leash (for stiff DiffIK)
    insert_xy_compliance: float = 0.0024  # [m/(N*s)] lateral compliance avoiding jamming
    insert_max_xy_vel: float = 0.0035  # [m/s]
    insert_xy_deadband: float = 0.06  # [N] low deadband so chamfer forces center the peg

    # SEATED stage.
    seated_depth_ratio: float = 0.96
    seated_force_threshold: float = 1.2  # [N]
    seated_target_force: float = 1.8  # [N]
    seated_debounce_steps: int = 3

    # Optional stiffness & passive velocity-damping profile for TaskSpaceImpedanceController
    # (both stiffness and wrench feedforward are ignored by position-mode DiffIKController).
    impedance_stiffness_approach: tuple[float, ...] | None = (600.0, 600.0, 600.0, 45.0, 45.0, 45.0)
    impedance_stiffness_contact: tuple[float, ...] | None = (1100.0, 1100.0, 1100.0, 60.0, 60.0, 45.0)
    impedance_stiffness_insert: tuple[float, ...] | None = (240.0, 240.0, 900.0, 35.0, 35.0, 40.0)
    extra_vel_damping: float = 70.0  # [N*s/m] passive translational viscosity suppressing rim snap
    extra_vel_damping_max_force: float = 4.0  # [N] per-axis clamp on passive damping wrench
    insert_cruise_damp_scale: float = 0.45  # damping ratio during straight bore cruise

    dt: float = 0.02  # [s] nominal policy step (fallback on step 0)


class ForceDockingBase(BasePolicy):
    """Shared base class for blind force-feedback docking policies."""

    def __init__(self, cfg: ForceDockingConfig) -> None:
        self.cfg = cfg
        self._state: str = "APPROACH"
        self._initialized: bool = False

        self._q_target: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._nominal_hole_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self._approach_traj: MultiWaypointTrajectory | None = None
        self._t0: float = 0.0
        self._prev_time: float = 0.0

        self._pos_ref: np.ndarray = np.zeros(3, dtype=np.float64)
        self._contact_z: float = 0.0

        # Wrench LPF & free-space tare state.
        self._wrench_filt: np.ndarray = np.zeros(6, dtype=np.float64)
        self._wrench_initialized: bool = False
        self._tare_samples: list[np.ndarray] = []
        self._wrench_bias: np.ndarray = np.zeros(6, dtype=np.float64)
        self._tare_done: bool = False

        # Adaptive effective axial compliance estimate C_z = (tcp_z - z_ref) / Fz [m/N].
        self._cz_est: float = 0.0004

        # Debounce counters.
        self._contact_count: int = 0
        self._drop_count: int = 0
        self._free_drop_count: int = 0
        self._seated_count: int = 0

    @property
    def state(self) -> str:
        """Current finite-state-machine phase."""
        return self._state

    @property
    def is_seated(self) -> bool:
        """Whether the policy has reached the ``SEATED`` state."""
        return self._state == "SEATED"

    def _raw_wrench(self, obs: Observation) -> np.ndarray:
        if self.cfg.wrench_source == "jac":
            return np.asarray(obs.wrench_jac, dtype=np.float64)
        return np.asarray(obs.wrench_ft, dtype=np.float64)

    def _update_wrench(self, obs: Observation) -> np.ndarray:
        raw = self._raw_wrench(obs) - self._wrench_bias
        alpha = float(np.clip(self.cfg.wrench_lpf_alpha, 0.01, 1.0))
        if not self._wrench_initialized:
            self._wrench_filt = raw.copy()
            self._wrench_initialized = True
        else:
            self._wrench_filt = alpha * raw + (1.0 - alpha) * self._wrench_filt
        return self._wrench_filt

    def _step_dt(self, obs: Observation) -> float:
        dt = float(obs.time - self._prev_time)
        self._prev_time = float(obs.time)
        if dt <= 1e-6 or dt > 0.2:
            return float(self.cfg.dt)
        return dt

    def _estimate_tip_pos(self, obs: Observation) -> np.ndarray:
        return obs.tcp_pos + quat_rotate_z(obs.tcp_quat, self.cfg.peg_exposed_length)

    def _update_compliance_estimate(self, tcp_z: float, fz: float) -> float:
        """Online estimate of effective axial compliance ``C_z = (tcp_z - z_ref) / Fz``."""
        if fz > 1.0:
            z_deflect = max(0.0, tcp_z - float(self._pos_ref[2]))
            cz_meas = z_deflect / fz
            self._cz_est = 0.20 * cz_meas + 0.80 * self._cz_est
        k_fz = (self.cfg.z_admit_beta * self._cz_est) / max(self.cfg.dt, 1e-3)
        return float(np.clip(k_fz, self.cfg.k_fz_min, self.cfg.k_fz_max))

    def _adaptive_z_leash(self, base_leash: float, force_cap: float) -> float:
        """Scale ``z_leash`` by online compliance ``C_z`` so stiff position servos cap force too."""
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

    def _on_enter_contact(self, obs: Observation, tip_z: float) -> None:
        """Optional subclass hook invoked when ``TOUCH_DOWN`` detects rim contact."""

    def _on_enter_insert(self, obs: Observation, tip_z: float, mouth_z: float) -> None:
        """Optional subclass hook invoked on any transition into ``INSERT``."""

    def reset(self, obs: Observation) -> None:
        if obs.nominal_hole_pos is None:
            raise ValueError(
                f"{type(self).__name__} requires obs.nominal_hole_pos (use AssemblyEnv)."
            )

        self._state = "APPROACH"
        self._initialized = True
        self._t0 = float(obs.time)
        self._prev_time = float(obs.time)
        self._q_target = np.asarray(obs.tcp_quat, dtype=np.float64).copy()
        self._nominal_hole_pos = np.asarray(obs.nominal_hole_pos, dtype=np.float64).copy()

        p_hover = self._nominal_hole_pos + np.array(
            [0.0, 0.0, self.cfg.peg_exposed_length + self.cfg.hover_clearance],
            dtype=np.float64,
        )
        self._approach_traj = MultiWaypointTrajectory(
            start_pos=obs.tcp_pos,
            start_quat=self._q_target,
            waypoints=[
                Waypoint(
                    pos=p_hover,
                    quat=self._q_target,
                    hold_time=self.cfg.approach_hold_time,
                )
            ],
            max_lin_vel=self.cfg.approach_max_lin_vel,
            min_segment_duration=self.cfg.approach_min_duration,
        )

        self._pos_ref = np.asarray(obs.tcp_pos, dtype=np.float64).copy()
        self._contact_z = float(self._nominal_hole_pos[2])

        self._wrench_filt = np.zeros(6, dtype=np.float64)
        self._wrench_initialized = False
        self._tare_samples = []
        self._wrench_bias = np.zeros(6, dtype=np.float64)
        self._tare_done = False

        self._cz_est = 0.0004
        self._contact_count = 0
        self._drop_count = 0
        self._free_drop_count = 0
        self._seated_count = 0
        self._on_reset(obs)

    def _step_approach(self, obs: Observation) -> ActionCommand:
        assert self._approach_traj is not None
        t_rel = float(obs.time - self._t0)
        sample = self._approach_traj.sample(t_rel)

        # Collect free-space wrench samples during hover dwell for sensor tare.
        if self.cfg.auto_tare and not self._tare_done:
            t_move_end = self._approach_traj.total_duration - self.cfg.approach_hold_time
            if t_rel >= t_move_end + 0.3 * self.cfg.approach_hold_time:
                self._tare_samples.append(self._raw_wrench(obs).copy())

        if sample.finished:
            if self.cfg.auto_tare and self._tare_samples and not self._tare_done:
                self._wrench_bias = np.mean(self._tare_samples, axis=0)
                self._wrench_filt = np.zeros(6, dtype=np.float64)
                self._tare_done = True
            self._pos_ref = np.array(
                [self._nominal_hole_pos[0], self._nominal_hole_pos[1], float(obs.tcp_pos[2])],
                dtype=np.float64,
            )
            self._contact_count = 0
            self._drop_count = 0
            self._state = "TOUCH_DOWN"
            return ActionCommand(
                mode="pose",
                pos=self._pos_ref.copy(),
                quat=self._q_target.copy(),
                stiffness=self._stiffness_array(self.cfg.impedance_stiffness_contact),
            )

        return ActionCommand(
            mode="pose",
            pos=sample.pos,
            quat=sample.quat,
            vel=sample.vel,
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_approach),
        )

    def _step_touchdown(
        self,
        obs: Observation,
        fz: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
        contact_state: str,
    ) -> ActionCommand:
        if tip_z < mouth_z - self.cfg.drop_depth_threshold:
            self._drop_count += 1
        else:
            self._drop_count = 0

        if fz > self.cfg.contact_force_threshold:
            self._contact_count += 1
        else:
            self._contact_count = 0

        if self._drop_count >= self.cfg.drop_debounce_steps:
            self._pos_ref = np.asarray(obs.tcp_pos, dtype=np.float64).copy()
            self._seated_count = 0
            self._on_enter_insert(obs, tip_z, mouth_z)
            self._state = "INSERT"
        elif self._contact_count >= self.cfg.contact_debounce_steps:
            self._contact_z = tip_z
            self._pos_ref[0] = float(obs.tcp_pos[0])
            self._pos_ref[1] = float(obs.tcp_pos[1])
            self._pos_ref[2] = float(obs.tcp_pos[2])
            self._drop_count = 0
            self._free_drop_count = 0
            self._on_enter_contact(obs, tip_z)
            self._state = contact_state
        else:
            self._pos_ref[0] = float(self._nominal_hole_pos[0])
            self._pos_ref[1] = float(self._nominal_hole_pos[1])
            clearance = tip_z - mouth_z
            vz_down = (
                self.cfg.touchdown_fast_vel
                if clearance > self.cfg.touchdown_slow_margin
                else self.cfg.touchdown_slow_vel
            )
            self._pos_ref[2] -= vz_down * dt

        return ActionCommand(
            mode="pose",
            pos=self._pos_ref.copy(),
            quat=self._q_target.copy(),
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_contact),
        )

    def _step_axial_contact_admittance(
        self,
        tcp_z: float,
        fz: float,
        target_force: float,
        over_hole: bool,
        dt: float,
    ) -> None:
        """Update ``self._pos_ref[2]`` with compliance-adapted axial force admittance & leash."""
        k_fz = self._update_compliance_estimate(tcp_z, fz)
        if over_hole:
            vz_ref = -self.cfg.hole_drop_vel
        else:
            vz_ref = float(
                np.clip(
                    k_fz * (fz - target_force),
                    -self.cfg.max_z_admit_down,
                    self.cfg.max_z_admit_up,
                )
            )
        self._pos_ref[2] += vz_ref * dt
        z_leash = self._adaptive_z_leash(
            self.cfg.max_z_push_leash,
            force_cap=max(2.5, 2.2 * target_force),
        )
        self._pos_ref[2] = max(float(self._pos_ref[2]), tcp_z - z_leash)

    def _step_insert_core(
        self,
        obs: Observation,
        fx: float,
        fy: float,
        fz: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
        extra_xy_vel: tuple[float, float] = (0.0, 0.0),
        quat: np.ndarray | None = None,
    ) -> ActionCommand:
        """Shared 3-stage insertion with compliance-scaled adaptive ``z_leash``."""
        est_depth = max(0.0, mouth_z - tip_z)
        rem_depth = self.cfg.hole_depth - est_depth
        q_cmd = self._q_target.copy() if quat is None else quat

        if (
            est_depth >= self.cfg.seated_depth_ratio * self.cfg.hole_depth
            and fz >= self.cfg.seated_force_threshold
        ):
            self._seated_count += 1
        else:
            self._seated_count = 0

        if self._seated_count >= self.cfg.seated_debounce_steps:
            self._pos_ref[0] = float(obs.tcp_pos[0])
            self._pos_ref[1] = float(obs.tcp_pos[1])
            self._state = "SEATED"
            return ActionCommand(
                mode="pose",
                pos=self._pos_ref.copy(),
                quat=self._q_target.copy(),
                stiffness=self._stiffness_array(self.cfg.impedance_stiffness_insert),
            )

        # Lateral force compliance + optional policy-specific chamfer-entry assist.
        vx = float(extra_xy_vel[0])
        vy = float(extra_xy_vel[1])
        f_xy_norm = math.hypot(fx, fy)
        if f_xy_norm > self.cfg.insert_xy_deadband:
            scale = (f_xy_norm - self.cfg.insert_xy_deadband) / f_xy_norm
            vx += self.cfg.insert_xy_compliance * fx * scale
            vy += self.cfg.insert_xy_compliance * fy * scale

        v_norm = math.hypot(vx, vy)
        if v_norm > self.cfg.insert_max_xy_vel:
            vx *= self.cfg.insert_max_xy_vel / v_norm
            vy *= self.cfg.insert_max_xy_vel / v_norm
        self._pos_ref[0] += vx * dt
        self._pos_ref[1] += vy * dt

        # 3-stage depth-scheduled speed + compliance-scaled adaptive z_leash.
        if est_depth < self.cfg.insert_entry_depth:
            v_down = self.cfg.insert_entry_vel
            z_leash = self._adaptive_z_leash(0.0020, self.cfg.insert_entry_leash_force_cap)
        elif rem_depth <= self.cfg.insert_final_zone:
            v_down = self.cfg.insert_final_vel
            z_leash = self._adaptive_z_leash(0.0035, self.cfg.insert_entry_leash_force_cap)
        elif rem_depth < self.cfg.insert_decel_margin:
            span = max(self.cfg.insert_decel_margin - self.cfg.insert_final_zone, 1e-6)
            frac = (rem_depth - self.cfg.insert_final_zone) / span
            v_down = self.cfg.insert_final_vel + frac * (
                self.cfg.insert_cruise_vel - self.cfg.insert_final_vel
            )
            z_leash = self._adaptive_z_leash(0.0060, self.cfg.insert_cruise_leash_force_cap)
        else:
            v_down = self.cfg.insert_cruise_vel
            z_leash = self._adaptive_z_leash(0.0060, self.cfg.insert_cruise_leash_force_cap)

        tcp_z = float(obs.tcp_pos[2])
        k_fz = self._update_compliance_estimate(tcp_z, fz)
        if fz > self.cfg.insert_force_limit:
            vz_ref = float(
                np.clip(
                    k_fz * (fz - self.cfg.insert_force_limit),
                    -self.cfg.insert_final_vel,
                    self.cfg.max_z_admit_up,
                )
            )
        elif tcp_z - float(self._pos_ref[2]) > z_leash:
            vz_ref = 0.0
        else:
            vz_ref = -v_down

        self._pos_ref[2] += vz_ref * dt
        min_z_leash = tcp_z - z_leash
        min_z_floor = mouth_z + self.cfg.peg_exposed_length - self.cfg.hole_depth - 0.008
        self._pos_ref[2] = max(float(self._pos_ref[2]), min_z_leash, min_z_floor)

        damp_scale = (
            1.0 if est_depth < self.cfg.insert_entry_depth else self.cfg.insert_cruise_damp_scale
        )
        return ActionCommand(
            mode="pose",
            pos=self._pos_ref.copy(),
            quat=q_cmd,
            wrench=self._damping_wrench(obs, scale=damp_scale),
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_insert),
        )

    def _step_seated(self, obs: Observation, fz: float, dt: float) -> ActionCommand:
        tcp_z = float(obs.tcp_pos[2])
        k_fz = self._update_compliance_estimate(tcp_z, fz)
        vz_ref = float(
            np.clip(
                k_fz * (fz - self.cfg.seated_target_force),
                -0.0015,
                0.0020,
            )
        )
        self._pos_ref[2] += vz_ref * dt
        return ActionCommand(
            mode="pose",
            pos=self._pos_ref.copy(),
            quat=self._q_target.copy(),
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_insert),
        )
