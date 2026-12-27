"""Coordinate-free SE(3) Baseline 2: 6D Swing x Twist force/moment admittance docking.

Strictly blind (no vision): inherits shared Task-Frame sensing (transform-then-LPF,
dual-mode bias/payload calibration), approach, touchdown, axial admittance, wedging
recovery, and SEATED attitude hold from :class:`ForceDockingBase`, adding:
- Tip-transported task-frame CoP guidance: ``d_hole = (+tau_v, -tau_u) / f_n``.
- 6D Swing x Twist rotational admittance:
  - Bore-following tilt compliance (``theta_u, theta_v``) with zero decay in
    ``INSERT`` / ``SEATED`` so tilted holes seat without wall-slam spikes.
  - Peg-axis ``tau_axial`` yaw admittance (``theta_n``) with zero bending-to-yaw
    leakage and anti-deadlock Torsional Dither for ``symmetry > 0`` workpieces.
- Wide-pitch fallback :class:`ArchimedeanSpiral` (suppressed when ``|tau_axial|``
  signals active chamfer contact) plus shallow ``INSERT -> ADMITTANCE_ALIGN``
  false-trigger recovery guard.

State machine:
    ``APPROACH`` -> ``TOUCH_DOWN`` -> ``ADMITTANCE_ALIGN`` -> ``INSERT``
    (with optional ``RETRACT_RECOVER``) -> ``SEATED``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand
from controllers.math_utils import quat_normalize, quat_rotate_z
from envs.base_arm_env import Observation
from policies.docking_common import (
    ArchimedeanSpiral,
    ForceDockingBase,
    ForceDockingConfig,
    WrenchSource,
)

AdmittanceState = Literal[
    "APPROACH", "TOUCH_DOWN", "ADMITTANCE_ALIGN", "INSERT", "RETRACT_RECOVER", "SEATED"
]

__all__ = [
    "AdmittanceDockingConfig",
    "AdmittanceDockingPolicy",
    "AdmittanceState",
    "WrenchSource",
]


def _deadzone(val: float, thresh: float) -> float:
    if val > thresh:
        return val - thresh
    if val < -thresh:
        return val + thresh
    return 0.0


@dataclass
class AdmittanceDockingConfig(ForceDockingConfig):
    """Configuration for :class:`AdmittanceDockingPolicy`."""

    # ADMITTANCE_ALIGN stage (lateral force + tip-transported bending moment / CoP).
    target_align_force: float = 1.4  # [N] gentle preload minimizing friction & snap-in impulse
    k_f_xy: float = 0.0008  # [m/(N*s)] chamfer lateral force admittance (never stalls moment)
    k_tau_xy: float = 20.0  # [1/s] brisk guidance gain on f_n-normalized tip CoP
    min_moment_vel: float = 0.0016  # [m/s] minimum brisk velocity once CoP exceeds deadband
    moment_lpf_alpha: float = 0.22  # smoothing on tip-transported moment against contact flicker
    moment_deadband: float = 0.00035  # [N*m] minimum raw tip moment magnitude
    cop_deadband: float = 0.00042  # [m] minimum CoP overhang lever arm
    force_xy_deadband: float = 0.12  # [N] deadband on lateral force
    max_align_xy_vel: float = 0.0016  # [m/s] keeps 500 Hz sliding chatter < 15 N on DiffIK too
    align_drop_threshold: float = 0.00022  # [m] chamfer drop below contact_w -> INSERT

    # 6D Swing (tilt) admittance (Section 2.5).
    k_rot_admit: float = 0.14  # [rad/(N*m*s)] flat-rim virtual RCC (stiff servos only)
    k_rot_leak: float = 1.5  # [1/s] passive leak preventing flat-surface rocking limit cycles
    rcc_stiff_cz_thresh: float = 0.00025  # [m/N] enable flat-rim virtual RCC only when stiff
    max_tilt_rad: float = 0.14  # [rad] (~8 deg cap supporting tilted holes cleanly)
    rcc_settle_time: float = 0.24  # [s] static zero-friction window on initial rim touch
    k_rot_insert: float = 0.85  # [rad/(N*m*s)] leak-free bore-following tilt compliance in INSERT
    insert_tilt_deadband: float = 0.015  # [N*m] ignores nominal vertical noise while tracking bore tilt
    max_tilt_rate_rad_s: float = math.radians(15.0)  # [rad/s] rate clamp preventing stiff-servo spikes

    # Peg-axis Twist (yaw) admittance + anti-deadlock Torsional Dither (for symmetry > 0).
    enable_yaw_admittance: bool = False  # auto-enabled when workpiece_symmetry > 0
    k_yaw_admit: float = 5.0  # [rad/(N*m*s)] damped gain avoiding overshoot inside bore
    yaw_torque_deadband: float = 0.0006  # [N*m]
    max_yaw_rate_rad_s: float = math.radians(18.0)  # [rad/s] rate clamp preventing stiff-servo spikes
    max_yaw_rad: float = math.radians(35.0)  # [rad]
    dither_amp_rad: float = math.radians(2.5)  # [rad] low-amplitude torsional dither (halved on stiff servos)
    dither_freq_hz: float = 1.0  # [Hz]
    dither_taper_start_depth: float = 0.0010  # [m]
    dither_taper_end_depth: float = 0.0018  # [m]

    # Safe fallback exploration when far from hole (weak moment) or prolonged alignment.
    fallback_delay: float = 0.10  # [s] weak-moment time before enabling fallback spiral
    fallback_recapture_cop: float = 0.0015  # [m] strong CoP threshold to recapture from fallback
    moment_stall_timeout: float = 7.5  # [s] continuous active-moment without drop -> safety spiral
    max_align_before_safety_spiral: float = 14.0  # [s] hard safety net -> tight uninterrupted spiral
    fallback_spiral_pitch: float = 0.0028  # [m/rev] fast outer sweep into ~4.2 mm CoP capture zone
    fallback_spiral_speed: float = 0.0019  # [m/s]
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
    """Coordinate-free 6D Swing x Twist force/moment admittance docking policy."""

    cfg: AdmittanceDockingConfig

    def __init__(self, cfg: AdmittanceDockingConfig | None = None) -> None:
        super().__init__(cfg or AdmittanceDockingConfig())
        self._theta_u: float = 0.0
        self._theta_v: float = 0.0
        self._theta_n: float = 0.0
        self._dither_phase: float = 0.0

        self._tau_tip_filt: np.ndarray = np.zeros(3, dtype=np.float64)
        self._tau_axial_filt: float = 0.0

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

    @property
    def _yaw_active(self) -> bool:
        return bool(self.cfg.enable_yaw_admittance or self.cfg.workpiece_symmetry > 0)

    def _dither_offset(self, est_depth: float, in_contact_align: bool, dt: float) -> float:
        if not self._yaw_active or self.cfg.dither_amp_rad <= 0.0:
            return 0.0
        if in_contact_align:
            scale = 1.0
        elif est_depth < self.cfg.dither_taper_start_depth:
            scale = 1.0
        elif est_depth < self.cfg.dither_taper_end_depth:
            span = max(
                self.cfg.dither_taper_end_depth - self.cfg.dither_taper_start_depth, 1e-6
            )
            scale = 1.0 - (est_depth - self.cfg.dither_taper_start_depth) / span
        else:
            return 0.0
        # Halve torsional dither amplitude on stiff position servos to avoid bore wall spikes.
        stiff_scale = 0.45 if self._cz_est < self.cfg.rcc_stiff_cz_thresh else 1.0
        self._dither_phase += 2.0 * math.pi * self.cfg.dither_freq_hz * dt
        return float(scale * stiff_scale * self.cfg.dither_amp_rad * math.sin(self._dither_phase))

    def _command_quat(self, dither_rad: float = 0.0) -> np.ndarray:
        if (
            abs(self._theta_u) < 1e-9
            and abs(self._theta_v) < 1e-9
            and abs(self._theta_n + dither_rad) < 1e-9
        ):
            return self._q_target.copy()
        return self._tf.compose_swing_twist_tcp_quat(
            self._theta_u, self._theta_v, self._theta_n + dither_rad
        )

    def _activate_stall_fallback(self) -> None:
        if self._stall_fallback_active:
            return
        self._fallback_spiral.set_pitch(min(self.cfg.fallback_spiral_pitch, 0.0022))
        self._stall_fallback_active = True

    def _on_reset(self, obs: Observation) -> None:
        self._theta_u = 0.0
        self._theta_v = 0.0
        self._theta_n = 0.0
        self._dither_phase = 0.0
        self._tau_tip_filt[:] = 0.0
        self._tau_axial_filt = 0.0
        self._align_elapsed = 0.0
        self._weak_moment_elapsed = 0.0
        self._active_moment_elapsed = 0.0
        self._in_outer_fallback = False
        self._recapture_count = 0
        self._guide_dir = None
        self._stall_fallback_active = False
        self._fallback_spiral.reset(
            np.zeros(2, dtype=np.float64), pitch=self.cfg.fallback_spiral_pitch
        )
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0

    def _on_enter_contact(self, obs: Observation, tip_w: float) -> None:
        self._tau_tip_filt[:] = 0.0
        self._tau_axial_filt = 0.0
        self._align_elapsed = 0.0
        self._weak_moment_elapsed = 0.0
        self._active_moment_elapsed = 0.0
        self._in_outer_fallback = False
        self._recapture_count = 0
        self._guide_dir = None
        self._stall_fallback_active = False
        self._fallback_spiral.reset(
            np.zeros(2, dtype=np.float64), pitch=self.cfg.fallback_spiral_pitch
        )

    def _on_enter_insert(
        self,
        obs: Observation,
        tip_w: float | None = None,
        mouth_w: float | None = None,
        *,
        tip_z: float | None = None,
        mouth_z: float | None = None,
    ) -> None:
        if tip_z is not None or mouth_z is not None:
            tw = 0.0 if tip_z is None else float(tip_z)
            mw = 0.0 if mouth_z is None else float(mouth_z)
            self._insert_best_depth = max(0.0, mw - tw)
        else:
            tw = float(self._estimate_tip_pos_task(obs)[2]) if tip_w is None else float(tip_w)
            self._insert_best_depth = self._est_depth(tw)
        self._insert_stall_time = 0.0

    def act(self, obs: Observation) -> ActionCommand:
        if not self._initialized:
            self.reset(obs)

        dt = self._step_dt(obs)
        # w_tip_T is already calibrated, transported to peg tip in F_T, and LPF-filtered.
        w_tip_T = self._update_wrench(obs)
        fu, fv, fn = float(w_tip_T[0]), float(w_tip_T[1]), float(w_tip_T[2])

        tip_T = self._estimate_tip_pos_task(obs)
        tip_w = float(tip_T[2])

        # Additional smoothing on tip moments against high-frequency contact flicker.
        alpha_m = float(np.clip(self.cfg.moment_lpf_alpha, 0.02, 1.0))
        self._tau_tip_filt = alpha_m * w_tip_T[3:] + (1.0 - alpha_m) * self._tau_tip_filt
        tu_tip, tv_tip = float(self._tau_tip_filt[0]), float(self._tau_tip_filt[1])

        # Peg-own-axis axial torque eliminates bending-to-yaw cross-leakage (Section 2.5).
        z_tip_T = self._tf.world_to_task_vec(
            -quat_rotate_z(quat_normalize(obs.tcp_quat), 1.0)
        )
        tau_axial_raw = float(np.dot(z_tip_T, w_tip_T[3:]))
        self._tau_axial_filt = (
            alpha_m * tau_axial_raw + (1.0 - alpha_m) * self._tau_axial_filt
        )

        if self._state == "APPROACH":
            return self._step_approach(obs)

        if self._state == "TOUCH_DOWN":
            self._theta_u = 0.0
            self._theta_v = 0.0
            self._theta_n = 0.0
            self._dither_phase = 0.0
            return self._step_touchdown(
                obs, fn=fn, tip_w=tip_w, dt=dt, contact_state="ADMITTANCE_ALIGN"
            )

        if self._state == "ADMITTANCE_ALIGN":
            return self._step_admittance_align(
                obs=obs,
                fu=fu,
                fv=fv,
                fn=fn,
                tu_tip=tu_tip,
                tv_tip=tv_tip,
                tip_T=tip_T,
                dt=dt,
            )

        if self._state == "RETRACT_RECOVER":
            return self._step_retract_recover(obs, tip_T=tip_T, fn=fn, dt=dt)

        if self._state == "INSERT":
            return self._step_insert(
                obs=obs,
                fu=fu,
                fv=fv,
                fn=fn,
                tu_tip=tu_tip,
                tv_tip=tv_tip,
                tip_T=tip_T,
                dt=dt,
            )

        # SEATED: strictly hold converged aligned orientation (NEVER reset tilt/yaw!).
        self._q_cmd = self._command_quat(dither_rad=0.0)
        return self._step_seated(obs, fn=fn, dt=dt)

    def _update_yaw_admittance(self, dt: float, fn: float) -> None:
        if not self._yaw_active or fn <= 0.4:
            return
        dz_tau = _deadzone(self._tau_axial_filt, self.cfg.yaw_torque_deadband)
        if abs(dz_tau) > 0.0:
            rate = float(
                np.clip(
                    self.cfg.k_yaw_admit * dz_tau,
                    -self.cfg.max_yaw_rate_rad_s,
                    self.cfg.max_yaw_rate_rad_s,
                )
            )
            self._theta_n = float(
                np.clip(
                    self._theta_n + rate * dt,
                    -self.cfg.max_yaw_rad,
                    self.cfg.max_yaw_rad,
                )
            )

    def _step_admittance_align(
        self,
        obs: Observation,
        fu: float,
        fv: float,
        fn: float,
        tu_tip: float,
        tv_tip: float,
        tip_T: np.ndarray,
        dt: float,
    ) -> ActionCommand:
        tip_w = float(tip_T[2])
        self._align_elapsed += dt
        if self._contact_w is not None and self.cfg.expected_axial_uncertainty > 0.0:
            drop_ref_w = self._contact_w
        else:
            drop_ref_w = min(0.0 if self._contact_w is None else self._contact_w, 0.0005)
        if tip_w < drop_ref_w - self.cfg.align_drop_threshold:
            self._drop_count += 1
        else:
            self._drop_count = 0

        if self._drop_count >= self.cfg.drop_debounce_steps:
            self._tip_ref_T = tip_T.copy()
            self._seated_count = 0
            self._reset_wedge_state(self._est_depth(tip_w))
            self._on_enter_insert(obs, tip_w, 0.0)
            self._state = "INSERT"
            dither = self._dither_offset(self._est_depth(tip_w), False, dt)
            self._q_cmd = self._command_quat(dither_rad=dither)
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_insert,
            )

        if fn < self.cfg.free_drop_force_thresh:
            self._free_drop_count += 1
        else:
            self._free_drop_count = 0
        over_hole = self._free_drop_count >= self.cfg.free_drop_debounce_steps

        # Flat-rim virtual RCC (active only on stiff position servos where C_n is tiny).
        if (
            self.cfg.k_rot_admit > 0.0
            and self._cz_est < self.cfg.rcc_stiff_cz_thresh
            and fn > 0.6
        ):
            self._theta_u = float(
                np.clip(
                    self._theta_u
                    + (self.cfg.k_rot_admit * tu_tip - self.cfg.k_rot_leak * self._theta_u) * dt,
                    -self.cfg.max_tilt_rad,
                    self.cfg.max_tilt_rad,
                )
            )
            self._theta_v = float(
                np.clip(
                    self._theta_v
                    + (self.cfg.k_rot_admit * tv_tip - self.cfg.k_rot_leak * self._theta_v) * dt,
                    -self.cfg.max_tilt_rad,
                    self.cfg.max_tilt_rad,
                )
            )
        else:
            # Decay only tiny flat-rim jitter when controller is already compliant.
            decay = math.exp(-dt / 0.12)
            self._theta_u *= decay
            self._theta_v *= decay

        # Peg-axis yaw admittance + low-amplitude torsional dither (symmetry > 0).
        settled = self._align_elapsed >= self.cfg.rcc_settle_time
        has_axial_torque = (
            self._yaw_active
            and abs(self._tau_axial_filt) > self.cfg.yaw_torque_deadband
            and fn > 0.4
        )
        if settled:
            self._update_yaw_admittance(dt, fn)

        # Eccentric bending moment / CoP guidance in Task Frame tangent plane (u, v).
        vu_guide = 0.0
        vv_guide = 0.0
        tau_norm = math.hypot(tu_tip, tv_tip)
        fn_denom = max(fn, 0.6)
        cop_u = tv_tip / fn_denom
        cop_v = -tu_tip / fn_denom
        cop_norm = math.hypot(cop_u, cop_v)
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

        # In outer fallback spiral, require sustained strong CoP or axial torque to recapture.
        if self._in_outer_fallback and not self._stall_fallback_active:
            if (
                (tau_norm > self.cfg.moment_deadband and cop_norm > self.cfg.fallback_recapture_cop)
                or has_axial_torque
            ):
                self._recapture_count += 1
            else:
                self._recapture_count = 0
            if self._recapture_count >= 3:
                self._in_outer_fallback = False
                self._recapture_count = 0
                if cop_norm > 1e-6:
                    self._guide_dir = np.array([cop_u / cop_norm, cop_v / cop_norm], dtype=np.float64)
                else:
                    self._guide_dir = None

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
                cop_hat = np.array([cop_u / cop_norm, cop_v / cop_norm], dtype=np.float64)
                if self._guide_dir is None:
                    self._guide_dir = cop_hat
                else:
                    v_tip_uv = float(np.linalg.norm(self._estimate_tip_vel_task(obs)[:2]))
                    dot_dir = float(np.dot(cop_hat, self._guide_dir))
                    if dot_dir >= -0.15 or v_tip_uv >= 0.0005:
                        blended = 0.25 * cop_hat + 0.75 * self._guide_dir
                        bn = float(np.linalg.norm(blended))
                        if bn > 1e-6:
                            self._guide_dir = blended / bn

                v_mag = min(
                    self.cfg.max_align_xy_vel,
                    self.cfg.min_moment_vel
                    + self.cfg.k_tau_xy * (cop_norm - self.cfg.cop_deadband),
                )
                vu_guide += v_mag * float(self._guide_dir[0])
                vv_guide += v_mag * float(self._guide_dir[1])
        elif settled and has_axial_torque and not self._stall_fallback_active:
            # Suppress outer fallback spiral when centered rectangular peg hits chamfer
            # symmetrically (CoP ~ 0) while generating strong axial yaw torque (MF-6).
            self._weak_moment_elapsed = 0.0
            self._in_outer_fallback = False
        elif settled:
            self._active_moment_elapsed = 0.0
            if not has_moment:
                self._weak_moment_elapsed += dt
                if self._weak_moment_elapsed >= self.cfg.fallback_delay:
                    self._in_outer_fallback = True
                    self._guide_dir = None

        if settled and (self._stall_fallback_active or self._in_outer_fallback):
            sp_uv = self._fallback_spiral.step(dt, speed_scale=0.3 if over_hole else 1.0)
            err_uv = sp_uv - self._tip_ref_T[:2]
            v_fb = self.cfg.fallback_track_gain * err_uv
            v_fb_norm = float(np.linalg.norm(v_fb))
            if v_fb_norm > self.cfg.fallback_spiral_speed:
                v_fb = v_fb * (self.cfg.fallback_spiral_speed / v_fb_norm)
            vu_guide += float(v_fb[0])
            vv_guide += float(v_fb[1])

        # Chamfer lateral force admittance (filtered against opposing rim friction).
        vu_f = 0.0
        vv_f = 0.0
        f_uv_norm = math.hypot(fu, fv)
        if f_uv_norm > self.cfg.force_xy_deadband:
            scale_f = (f_uv_norm - self.cfg.force_xy_deadband) / f_uv_norm
            vu_f = self.cfg.k_f_xy * fu * scale_f
            vv_f = self.cfg.k_f_xy * fv * scale_f
            guide_norm = math.hypot(vu_guide, vv_guide)
            if guide_norm > 1e-6:
                dot_gf = vu_guide * vu_f + vv_guide * vv_f
                if dot_gf < 0.0:
                    proj = dot_gf / (guide_norm * guide_norm)
                    vu_f -= proj * vu_guide
                    vv_f -= proj * vv_guide

        vu = vu_guide + vu_f
        vv = vv_guide + vv_f
        v_cap = 0.35 * self.cfg.max_align_xy_vel if over_hole else self.cfg.max_align_xy_vel
        v_uv_norm = math.hypot(vu, vv)
        if v_uv_norm > v_cap:
            vu *= v_cap / v_uv_norm
            vv *= v_cap / v_uv_norm

        next_uv = self._tip_ref_T[:2] + np.array([vu * dt, vv * dt], dtype=np.float64)
        rel_norm = float(np.linalg.norm(next_uv))
        if rel_norm > self.cfg.max_search_radius:
            next_uv = next_uv * (self.cfg.max_search_radius / rel_norm)
        delta_uv = next_uv - tip_T[:2]
        d_norm = float(np.linalg.norm(delta_uv))
        if d_norm > self.cfg.max_xy_lag_leash:
            next_uv = tip_T[:2] + delta_uv * (self.cfg.max_xy_lag_leash / d_norm)
        self._tip_ref_T[0] = float(next_uv[0])
        self._tip_ref_T[1] = float(next_uv[1])

        self._step_axial_contact_admittance(
            tip_w=tip_w,
            fn=fn,
            target_force=self.cfg.target_align_force,
            over_hole=over_hole,
            dt=dt,
        )

        # Apply gentle torsional dither during contact alignment for symmetry > 0.
        dither = self._dither_offset(0.0, settled and not over_hole, dt)
        self._q_cmd = self._command_quat(dither_rad=dither)

        return self._make_cmd(
            pos=self._tip_pivot_pos(),
            quat=self._q_cmd.copy(),
            wrench=self._damping_wrench(obs),
            stiffness=self.cfg.impedance_stiffness_contact,
        )

    def _step_insert(
        self,
        obs: Observation,
        fu: float,
        fv: float,
        fn: float,
        tu_tip: float,
        tv_tip: float,
        tip_T: np.ndarray,
        dt: float,
    ) -> ActionCommand:
        tip_w = float(tip_T[2])
        est_depth = self._est_depth(tip_w)

        # Leak-free bore-following tilt compliance (tracks tilted holes without snapping back).
        if est_depth >= 0.0005 and fn > 0.6 and self.cfg.k_rot_insert > 0.0:
            dz_tu = _deadzone(tu_tip, self.cfg.insert_tilt_deadband)
            dz_tv = _deadzone(tv_tip, self.cfg.insert_tilt_deadband)
            if dz_tu != 0.0 or dz_tv != 0.0:
                ru = float(
                    np.clip(
                        self.cfg.k_rot_insert * dz_tu,
                        -self.cfg.max_tilt_rate_rad_s,
                        self.cfg.max_tilt_rate_rad_s,
                    )
                )
                rv = float(
                    np.clip(
                        self.cfg.k_rot_insert * dz_tv,
                        -self.cfg.max_tilt_rate_rad_s,
                        self.cfg.max_tilt_rate_rad_s,
                    )
                )
                self._theta_u = float(
                    np.clip(
                        self._theta_u + ru * dt,
                        -self.cfg.max_tilt_rad,
                        self.cfg.max_tilt_rad,
                    )
                )
                self._theta_v = float(
                    np.clip(
                        self._theta_v + rv * dt,
                        -self.cfg.max_tilt_rad,
                        self.cfg.max_tilt_rad,
                    )
                )

        # Keep yaw admittance active throughout INSERT (dither strictly tapers off by 2.8 mm)
        # so residual wall twist torque relaxes smoothly to zero yaw error.
        if self._yaw_active:
            self._update_yaw_admittance(dt, fn)
        dither = self._dither_offset(est_depth, False, dt)
        self._q_cmd = self._command_quat(dither_rad=dither)

        # False-trigger recovery guard: if INSERT was entered prematurely due to micro-chatter
        # and depth stalls below 1.5 mm under axial contact, fall back to ADMITTANCE_ALIGN.
        if est_depth > self._insert_best_depth + 0.00015:
            self._insert_best_depth = est_depth
            self._insert_stall_time = 0.0
        elif est_depth < self.cfg.insert_false_trigger_depth and fn > 1.2:
            self._insert_stall_time += dt
        else:
            self._insert_stall_time = 0.0

        if (
            est_depth < self.cfg.insert_false_trigger_depth
            and self._insert_stall_time >= self.cfg.insert_false_trigger_timeout
        ):
            self._tip_ref_T = tip_T.copy()
            self._contact_w = tip_w if self._contact_w is None else min(self._contact_w, tip_w)
            self._drop_count = 0
            self._insert_stall_time = 0.0
            self._in_outer_fallback = True
            self._guide_dir = None
            self._state = "ADMITTANCE_ALIGN"
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

        # Gentle CoP assist strictly on the shallow 45-deg chamfer entry lip (< 1.8 mm).
        extra_uv = (0.0, 0.0)
        if est_depth < 0.0018 and fn > 1.2:
            cop_u = tv_tip / max(fn, 0.8)
            cop_v = -tu_tip / max(fn, 0.8)
            cop_n = math.hypot(cop_u, cop_v)
            if cop_n > 0.0008:
                extra_uv = (0.0009 * (cop_u / cop_n), 0.0009 * (cop_v / cop_n))

        return self._step_insert_core(
            obs=obs,
            fu=fu,
            fv=fv,
            fn=fn,
            tip_T=tip_T,
            dt=dt,
            extra_uv_vel=extra_uv,
            quat=self._q_cmd.copy(),
            tu_tip=tu_tip,
            tv_tip=tv_tip,
        )
