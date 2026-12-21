"""Phase 3 Baseline 2: Pure force/moment admittance auto-docking policy.

Strictly blind (no vision): inherits shared sensing, approach, touchdown,
compliance-scaled axial admittance/leash, 3-stage insertion, and seating from
:class:`ForceDockingBase`, adding:
- Tip-transported eccentric bending moment / Center-of-Pressure (CoP) guidance:
  ``tau_tip = tau_tcp + (p_tcp - p_tip) x F``, ``CoP = (+Ty_tip, -Tx_tip) / Fz``.
- Chamfer lateral force admittance (``vx += k_f * Fx``, ``vy += k_f * Fy``)
  with anti-friction projection and anti-rocking hysteresis.
- Stiffness-gated damped virtual RCC for stiff position servos (``DiffIK``).
- Wide-pitch fallback :class:`ArchimedeanSpiral` outside the rim overhang zone
  plus false-trigger ``INSERT -> ADMITTANCE_ALIGN`` recovery guard.

State machine:
    ``APPROACH`` -> ``TOUCH_DOWN`` -> ``ADMITTANCE_ALIGN`` -> ``INSERT`` -> ``SEATED``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand
from controllers.math_utils import quat_mul, quat_rotate_z, rotvec_to_quat
from envs.base_arm_env import Observation
from policies.docking_common import (
    ArchimedeanSpiral,
    ForceDockingBase,
    ForceDockingConfig,
    WrenchSource,
)

AdmittanceState = Literal["APPROACH", "TOUCH_DOWN", "ADMITTANCE_ALIGN", "INSERT", "SEATED"]

__all__ = [
    "AdmittanceDockingConfig",
    "AdmittanceDockingPolicy",
    "AdmittanceState",
    "WrenchSource",
]


@dataclass
class AdmittanceDockingConfig(ForceDockingConfig):
    """Configuration for :class:`AdmittanceDockingPolicy`."""

    # ADMITTANCE_ALIGN stage (lateral force + tip-transported bending moment / CoP).
    target_align_force: float = 1.4  # [N] gentle preload minimizing friction & snap-in impulse
    k_f_xy: float = 0.0008  # [m/(N*s)] chamfer lateral force admittance (never stalls moment)
    k_tau_xy: float = 20.0  # [1/s] brisk guidance gain on Fz-normalized tip CoP
    min_moment_vel: float = 0.0016  # [m/s] minimum brisk velocity once CoP exceeds deadband
    moment_lpf_alpha: float = 0.22  # smoothing on tip-transported moment against contact flicker
    moment_deadband: float = 0.00035  # [N*m] minimum raw tip moment magnitude
    cop_deadband: float = 0.00042  # [m] minimum CoP overhang lever arm
    force_xy_deadband: float = 0.12  # [N] deadband on lateral force
    max_align_xy_vel: float = 0.0017  # [m/s] keeps 500 Hz sliding chatter < 13 N
    align_drop_threshold: float = 0.00022  # [m] chamfer drop below contact_z -> INSERT

    # Damped virtual RCC (active only on stiff position servos where C_z is tiny).
    k_rot_admit: float = 0.14  # [rad/(N*m*s)]
    k_rot_leak: float = 1.5  # [1/s] passive leak preventing flat-surface rocking limit cycles
    rcc_stiff_cz_thresh: float = 0.00025  # [m/N] enable virtual RCC only when controller is stiff
    max_tilt_rad: float = 0.003  # [rad] (~0.17 deg clamp)
    rcc_settle_time: float = 0.24  # [s] static zero-friction window on initial rim touch

    # Safe fallback exploration when far from hole (weak moment) or prolonged alignment.
    fallback_delay: float = 0.10  # [s] weak-moment time before enabling fallback spiral
    fallback_recapture_cop: float = 0.0015  # [m] strong CoP threshold to recapture from fallback
    moment_stall_timeout: float = 7.5  # [s] continuous active-moment without drop -> safety spiral
    max_align_before_safety_spiral: float = 14.0  # [s] hard safety net -> tight uninterrupted spiral
    fallback_spiral_pitch: float = 0.0026  # [m/rev] fast outer sweep into ~4.2 mm CoP capture zone
    fallback_spiral_speed: float = 0.0017  # [m/s]
    fallback_track_gain: float = 4.0  # [1/s]
    max_search_radius: float = 0.0095  # [m] safety radius around nominal hole

    # INSERT false-trigger recovery guard (returns to ADMITTANCE_ALIGN if stalled on rim).
    insert_false_trigger_depth: float = 0.0015  # [m] shallow depth threshold for false-trigger check
    insert_false_trigger_timeout: float = 1.2  # [s] no-progress contact time -> fallback to ALIGN

    # Overrides tuned specifically for admittance docking.
    max_xy_lag_leash: float = 0.0018
    insert_cruise_vel: float = 0.0068
    insert_xy_compliance: float = 0.0026


class AdmittanceDockingPolicy(ForceDockingBase):
    """Pure force/moment admittance auto-docking baseline policy."""

    cfg: AdmittanceDockingConfig

    def __init__(self, cfg: AdmittanceDockingConfig | None = None) -> None:
        super().__init__(cfg or AdmittanceDockingConfig())
        self._tilt_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._tau_tip_filt: np.ndarray = np.zeros(3, dtype=np.float64)

        self._align_elapsed: float = 0.0
        self._weak_moment_elapsed: float = 0.0
        self._active_moment_elapsed: float = 0.0
        self._in_outer_fallback: bool = False
        self._recapture_count: int = 0
        self._guide_dir: np.ndarray | None = None
        self._stall_fallback_active: bool = False

        self._fallback_spiral = ArchimedeanSpiral(
            pitch=self.cfg.fallback_spiral_pitch,
            speed=self.cfg.fallback_spiral_speed,
            max_radius=self.cfg.max_search_radius,
        )

        # False-trigger INSERT recovery state.
        self._insert_best_depth: float = 0.0
        self._insert_stall_time: float = 0.0

    def _command_quat(self) -> np.ndarray:
        if float(np.linalg.norm(self._tilt_xy)) < 1e-9:
            return self._q_target.copy()
        rotvec = np.array([self._tilt_xy[0], self._tilt_xy[1], 0.0], dtype=np.float64)
        return quat_mul(rotvec_to_quat(rotvec), self._q_target)

    def _activate_stall_fallback(self) -> None:
        if self._stall_fallback_active:
            return
        self._fallback_spiral.set_pitch(min(self.cfg.fallback_spiral_pitch, 0.0015))
        self._stall_fallback_active = True

    def _on_reset(self, obs: Observation) -> None:
        self._tilt_xy[:] = 0.0
        self._tau_tip_filt[:] = 0.0
        self._align_elapsed = 0.0
        self._weak_moment_elapsed = 0.0
        self._active_moment_elapsed = 0.0
        self._in_outer_fallback = False
        self._recapture_count = 0
        self._guide_dir = None
        self._stall_fallback_active = False
        self._fallback_spiral.reset(
            self._nominal_hole_pos[:2], pitch=self.cfg.fallback_spiral_pitch
        )
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0

    def _on_enter_contact(self, obs: Observation, tip_z: float) -> None:
        self._tau_tip_filt[:] = 0.0
        self._align_elapsed = 0.0
        self._weak_moment_elapsed = 0.0
        self._active_moment_elapsed = 0.0
        self._in_outer_fallback = False
        self._recapture_count = 0
        self._guide_dir = None
        self._stall_fallback_active = False
        self._fallback_spiral.reset(
            self._nominal_hole_pos[:2], pitch=self.cfg.fallback_spiral_pitch
        )

    def _on_enter_insert(self, obs: Observation, tip_z: float, mouth_z: float) -> None:
        self._insert_best_depth = max(0.0, mouth_z - tip_z)
        self._insert_stall_time = 0.0

    def act(self, obs: Observation) -> ActionCommand:
        if not self._initialized:
            self.reset(obs)

        dt = self._step_dt(obs)
        wrench = self._update_wrench(obs)
        f_tcp = wrench[:3]
        t_tcp = wrench[3:]
        fx, fy, fz = float(f_tcp[0]), float(f_tcp[1]), float(f_tcp[2])

        # Transport wrench moment from TCP down to peg tip to cancel friction lever arm.
        r_tcp_to_tip = quat_rotate_z(obs.tcp_quat, self.cfg.peg_exposed_length)
        tip_z = float((obs.tcp_pos + r_tcp_to_tip)[2])
        mouth_z = float(self._nominal_hole_pos[2])

        tau_tip_raw = t_tcp + np.cross(-r_tcp_to_tip, f_tcp)
        alpha_m = float(np.clip(self.cfg.moment_lpf_alpha, 0.02, 1.0))
        self._tau_tip_filt = alpha_m * tau_tip_raw + (1.0 - alpha_m) * self._tau_tip_filt
        tx_tip, ty_tip = float(self._tau_tip_filt[0]), float(self._tau_tip_filt[1])

        if self._state == "APPROACH":
            return self._step_approach(obs)

        if self._state == "TOUCH_DOWN":
            self._tilt_xy[:] = 0.0
            return self._step_touchdown(
                obs, fz=fz, tip_z=tip_z, mouth_z=mouth_z, dt=dt, contact_state="ADMITTANCE_ALIGN"
            )

        if self._state == "ADMITTANCE_ALIGN":
            return self._step_admittance_align(
                obs=obs,
                fx=fx,
                fy=fy,
                fz=fz,
                tx_tip=tx_tip,
                ty_tip=ty_tip,
                tip_z=tip_z,
                mouth_z=mouth_z,
                dt=dt,
            )

        if self._state == "INSERT":
            return self._step_insert(
                obs=obs,
                fx=fx,
                fy=fy,
                fz=fz,
                tx_tip=tx_tip,
                ty_tip=ty_tip,
                tip_z=tip_z,
                mouth_z=mouth_z,
                dt=dt,
            )

        self._tilt_xy[:] = 0.0
        return self._step_seated(obs, fz=fz, dt=dt)

    def _step_admittance_align(
        self,
        obs: Observation,
        fx: float,
        fy: float,
        fz: float,
        tx_tip: float,
        ty_tip: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
    ) -> ActionCommand:
        self._align_elapsed += dt
        drop_ref_z = min(self._contact_z, mouth_z + 0.0005)
        if tip_z < drop_ref_z - self.cfg.align_drop_threshold:
            self._drop_count += 1
        else:
            self._drop_count = 0

        if self._drop_count >= self.cfg.drop_debounce_steps:
            self._pos_ref = np.asarray(obs.tcp_pos, dtype=np.float64).copy()
            self._seated_count = 0
            self._on_enter_insert(obs, tip_z, mouth_z)
            self._state = "INSERT"
            return ActionCommand(
                mode="pose",
                pos=self._pos_ref.copy(),
                quat=self._command_quat(),
                wrench=self._damping_wrench(obs),
                stiffness=self._stiffness_array(self.cfg.impedance_stiffness_insert),
            )

        if fz < self.cfg.free_drop_force_thresh:
            self._free_drop_count += 1
        else:
            self._free_drop_count = 0
        over_hole = self._free_drop_count >= self.cfg.free_drop_debounce_steps

        # Damped virtual RCC: active only when online compliance C_z indicates a stiff
        # position-mode controller (torque-mode Impedance already complies passively).
        if (
            self.cfg.k_rot_admit > 0.0
            and self._cz_est < self.cfg.rcc_stiff_cz_thresh
            and fz > 0.6
        ):
            self._tilt_xy[0] = float(
                np.clip(
                    self._tilt_xy[0]
                    + (self.cfg.k_rot_admit * tx_tip - self.cfg.k_rot_leak * self._tilt_xy[0]) * dt,
                    -self.cfg.max_tilt_rad,
                    self.cfg.max_tilt_rad,
                )
            )
            self._tilt_xy[1] = float(
                np.clip(
                    self._tilt_xy[1]
                    + (self.cfg.k_rot_admit * ty_tip - self.cfg.k_rot_leak * self._tilt_xy[1]) * dt,
                    -self.cfg.max_tilt_rad,
                    self.cfg.max_tilt_rad,
                )
            )
        else:
            self._tilt_xy *= math.exp(-dt / 0.12)

        # Eccentric bending moment / CoP guidance (after static settle window where F_xy ~ 0).
        vx_guide = 0.0
        vy_guide = 0.0
        tau_norm = math.hypot(tx_tip, ty_tip)
        fz_denom = max(fz, 0.6)
        cop_x = ty_tip / fz_denom
        cop_y = -tx_tip / fz_denom
        cop_norm = math.hypot(cop_x, cop_y)
        settled = self._align_elapsed >= self.cfg.rcc_settle_time
        has_moment = (
            settled
            and tau_norm > self.cfg.moment_deadband
            and cop_norm > self.cfg.cop_deadband
        )

        if (
            self._align_elapsed >= self.cfg.max_align_before_safety_spiral
            and not self._stall_fallback_active
        ):
            self._activate_stall_fallback()

        # In outer fallback spiral, require sustained strong CoP before recapturing.
        if self._in_outer_fallback and not self._stall_fallback_active:
            if tau_norm > self.cfg.moment_deadband and cop_norm > self.cfg.fallback_recapture_cop:
                self._recapture_count += 1
            else:
                self._recapture_count = 0
            if self._recapture_count >= 3:
                self._in_outer_fallback = False
                self._recapture_count = 0
                self._guide_dir = np.array([cop_x / cop_norm, cop_y / cop_norm], dtype=np.float64)

        use_moment = (
            has_moment
            and not self._in_outer_fallback
            and not self._stall_fallback_active
        )
        if use_moment:
            self._weak_moment_elapsed = 0.0
            self._active_moment_elapsed += dt
            if self._active_moment_elapsed >= self.cfg.moment_stall_timeout:
                self._activate_stall_fallback()
            else:
                cop_hat = np.array([cop_x / cop_norm, cop_y / cop_norm], dtype=np.float64)
                if self._guide_dir is None:
                    self._guide_dir = cop_hat
                else:
                    v_xy_actual = float(np.linalg.norm(obs.tcp_vel[:2]))
                    dot_dir = float(np.dot(cop_hat, self._guide_dir))
                    if dot_dir >= -0.15 or v_xy_actual >= 0.0005:
                        blended = 0.25 * cop_hat + 0.75 * self._guide_dir
                        bn = float(np.linalg.norm(blended))
                        if bn > 1e-6:
                            self._guide_dir = blended / bn

                v_mag = min(
                    self.cfg.max_align_xy_vel,
                    self.cfg.min_moment_vel
                    + self.cfg.k_tau_xy * (cop_norm - self.cfg.cop_deadband),
                )
                vx_guide += v_mag * float(self._guide_dir[0])
                vy_guide += v_mag * float(self._guide_dir[1])
        elif settled:
            self._active_moment_elapsed = 0.0
            if not has_moment:
                self._weak_moment_elapsed += dt
                if self._weak_moment_elapsed >= self.cfg.fallback_delay:
                    self._in_outer_fallback = True
                    self._guide_dir = None

        if settled and (self._stall_fallback_active or self._in_outer_fallback):
            sp_xy = self._fallback_spiral.step(dt, speed_scale=0.3 if over_hole else 1.0)
            err_xy = sp_xy - self._pos_ref[:2]
            v_fb = self.cfg.fallback_track_gain * err_xy
            v_fb_norm = float(np.linalg.norm(v_fb))
            if v_fb_norm > self.cfg.fallback_spiral_speed:
                v_fb = v_fb * (self.cfg.fallback_spiral_speed / v_fb_norm)
            vx_guide += float(v_fb[0])
            vy_guide += float(v_fb[1])

        # Chamfer lateral force admittance (filtered against opposing rim friction).
        vx_f = 0.0
        vy_f = 0.0
        f_xy_norm = math.hypot(fx, fy)
        if f_xy_norm > self.cfg.force_xy_deadband:
            scale_f = (f_xy_norm - self.cfg.force_xy_deadband) / f_xy_norm
            vx_f = self.cfg.k_f_xy * fx * scale_f
            vy_f = self.cfg.k_f_xy * fy * scale_f
            guide_norm = math.hypot(vx_guide, vy_guide)
            if guide_norm > 1e-6:
                dot_gf = vx_guide * vx_f + vy_guide * vy_f
                if dot_gf < 0.0:
                    proj = dot_gf / (guide_norm * guide_norm)
                    vx_f -= proj * vx_guide
                    vy_f -= proj * vy_guide

        vx = vx_guide + vx_f
        vy = vy_guide + vy_f
        v_cap = 0.35 * self.cfg.max_align_xy_vel if over_hole else self.cfg.max_align_xy_vel
        v_xy_norm = math.hypot(vx, vy)
        if v_xy_norm > v_cap:
            vx *= v_cap / v_xy_norm
            vy *= v_cap / v_xy_norm

        next_xy = self._pos_ref[:2] + np.array([vx * dt, vy * dt], dtype=np.float64)
        rel_xy = next_xy - self._nominal_hole_pos[:2]
        rel_norm = float(np.linalg.norm(rel_xy))
        if rel_norm > self.cfg.max_search_radius:
            next_xy = self._nominal_hole_pos[:2] + rel_xy * (self.cfg.max_search_radius / rel_norm)
        delta_xy = next_xy - obs.tcp_pos[:2]
        d_norm = float(np.linalg.norm(delta_xy))
        if d_norm > self.cfg.max_xy_lag_leash:
            next_xy = obs.tcp_pos[:2] + delta_xy * (self.cfg.max_xy_lag_leash / d_norm)
        self._pos_ref[0] = float(next_xy[0])
        self._pos_ref[1] = float(next_xy[1])

        self._step_axial_contact_admittance(
            tcp_z=float(obs.tcp_pos[2]),
            fz=fz,
            target_force=self.cfg.target_align_force,
            over_hole=over_hole,
            dt=dt,
        )

        return ActionCommand(
            mode="pose",
            pos=self._pos_ref.copy(),
            quat=self._command_quat(),
            wrench=self._damping_wrench(obs),
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_contact),
        )

    def _step_insert(
        self,
        obs: Observation,
        fx: float,
        fy: float,
        fz: float,
        tx_tip: float,
        ty_tip: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
    ) -> ActionCommand:
        self._tilt_xy *= math.exp(-dt / 0.12)
        est_depth = max(0.0, mouth_z - tip_z)

        # False-trigger recovery guard: if INSERT was entered prematurely due to micro-chatter
        # and depth stalls below 1.5 mm under axial contact, fall back to ADMITTANCE_ALIGN.
        if est_depth > self._insert_best_depth + 0.00015:
            self._insert_best_depth = est_depth
            self._insert_stall_time = 0.0
        elif est_depth < self.cfg.insert_false_trigger_depth and fz > 1.2:
            self._insert_stall_time += dt
        else:
            self._insert_stall_time = 0.0

        if (
            est_depth < self.cfg.insert_false_trigger_depth
            and self._insert_stall_time >= self.cfg.insert_false_trigger_timeout
        ):
            self._pos_ref = np.asarray(obs.tcp_pos, dtype=np.float64).copy()
            self._contact_z = min(self._contact_z, tip_z)
            self._drop_count = 0
            self._insert_stall_time = 0.0
            self._in_outer_fallback = True
            self._guide_dir = None
            self._state = "ADMITTANCE_ALIGN"
            return ActionCommand(
                mode="pose",
                pos=self._pos_ref.copy(),
                quat=self._command_quat(),
                wrench=self._damping_wrench(obs),
                stiffness=self._stiffness_array(self.cfg.impedance_stiffness_contact),
            )

        # Gentle CoP assist strictly on the shallow 45-deg chamfer entry lip (< 1.8 mm)
        # to avoid chamfer stiction deadlock; completely disabled inside the straight bore.
        extra_xy = (0.0, 0.0)
        if est_depth < 0.0018 and fz > 1.2:
            cop_x = ty_tip / max(fz, 0.8)
            cop_y = -tx_tip / max(fz, 0.8)
            cop_n = math.hypot(cop_x, cop_y)
            if cop_n > 0.0008:
                extra_xy = (0.0014 * (cop_x / cop_n), 0.0014 * (cop_y / cop_n))

        cmd = self._step_insert_core(
            obs=obs,
            fx=fx,
            fy=fy,
            fz=fz,
            tip_z=tip_z,
            mouth_z=mouth_z,
            dt=dt,
            extra_xy_vel=extra_xy,
            quat=self._command_quat(),
        )
        if self._state == "SEATED":
            self._tilt_xy[:] = 0.0
        return cmd
