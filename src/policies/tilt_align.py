"""Coordinate-free SE(3) Baseline 3: Active Tilt-and-Align docking policy.

Designed specifically for chamferless sharp-rim holes (``rod_no_chamfer``),
tilted bores, and arbitrary 3D cylindrical assemblies (Locked Q4: Option A):
- Pre-tilts the peg by ``pre_tilt_rad`` (4-6 deg) around its tip so a leading
  rim edge protrudes downward by ``r_peg * sin(pre_tilt)`` (~0.35-0.45 mm).
- Scans the tangent plane ``(u, v)`` with a tight Archimedean spiral until the
  leading edge hooks cleanly into the sharp hole rim (depth drop + moment flip).
- Un-tilts smoothly around the peg tip while applying a gentle lateral bias
  toward the caught rim so the leading edge stays hooked while aligning with
  the bore axis.
- Holds converged orientation through ``INSERT`` and ``SEATED``.

State machine:
    ``APPROACH`` -> ``PRE_TILT`` -> ``TOUCH_DOWN`` -> ``TILT_SEARCH`` ->
    ``UN_TILT_ALIGN`` -> ``INSERT`` (with optional ``RETRACT_RECOVER``) -> ``SEATED``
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

TiltAlignState = Literal[
    "APPROACH",
    "PRE_TILT",
    "TOUCH_DOWN",
    "TILT_SEARCH",
    "UN_TILT_ALIGN",
    "INSERT",
    "RETRACT_RECOVER",
    "SEATED",
]

__all__ = ["TiltAndAlignConfig", "TiltAndAlignPolicy", "TiltAlignState", "WrenchSource"]


def _deadzone(val: float, thresh: float) -> float:
    if val > thresh:
        return val - thresh
    if val < -thresh:
        return val + thresh
    return 0.0


@dataclass
class TiltAndAlignConfig(ForceDockingConfig):
    """Configuration for :class:`TiltAndAlignPolicy`."""

    pre_tilt_rad: float = math.radians(6.0)  # [rad] 4-6 deg leading-edge pre-tilt
    pre_tilt_duration: float = 0.60  # [s] smooth tip-pivoted pre-tilt ramp
    pre_tilt_settle_time: float = 0.15  # [s] dwell before touchdown

    # TILT_SEARCH stage.
    target_search_force: float = 1.0  # [N] gentle preload minimizing sharp-edge drag
    spiral_pitch: float = 0.0024  # [m/rev] wider capture thanks to tilted leading edge
    spiral_speed: float = 0.0029  # [m/s] covers r=7.1 mm corners with comfortable margin
    max_search_radius: float = 0.0090  # [m]
    hook_drop_threshold: float = 0.00012  # [m] lowest-edge drop (flat plate noise < 0.01 mm!)
    tilt_flip_timeout: float = 50.0  # [s] let spiral finish outer corners before flipping azimuth
    psi_slew_rate_rad_s: float = math.radians(45.0)  # [rad/s] smooth azimuth transition (no spikes!)

    # UN_TILT_ALIGN stage (maintain gentle rim-hugging bias while un-tilting around tip).
    untilt_rate_rad_s: float = math.radians(12.0)  # [rad/s] compliant servos
    stiff_untilt_rate_rad_s: float = math.radians(4.0)  # [rad/s] stiff position servos (DiffIK)
    stiff_psi_slew_rate_rad_s: float = math.radians(18.0)  # [rad/s] stiff position servos (DiffIK)
    rcc_stiff_cz_thresh: float = 0.00025  # [m/N] compliance threshold identifying stiff servos
    untilt_force_gate_ratio: float = 1.8  # pause/slow un-tilting when fn > ratio * untilt_target_force
    untilt_lateral_gate_force: float = 2.2  # [N] pause/slow un-tilting under sharp-edge lateral snag
    stiff_untilt_bias_scale: float = 1.8  # keeps DiffIK rim-hugging slide crisp (~0.72 mm/s)
    stiff_search_speed_scale: float = 0.88  # covers ±5 mm corners comfortably inside 55 s
    untilt_bias_vel: float = 0.0004  # [m/s] keeps leading edge hooked against rim while un-tilting
    untilt_target_force: float = 1.0  # [N]
    untilt_aligned_tol_rad: float = math.radians(0.5)  # [rad]
    untilt_lose_hook_tol: float = 0.00004  # [m]
    untilt_confirm_depth: float = 0.0005  # [m] require real bore entry before transitioning to INSERT
    untilt_confirm_min_depth: float = 0.00015  # [m] lowest-edge depth confirming catch in sharp rim
    insert_false_trigger_depth: float = 0.0012  # [m]
    insert_false_trigger_timeout: float = 1.0  # [s]
    untilt_timeout: float = 3.2  # [s] generous window for force-gated / stiff-servo straightening
    untilt_k_rot_admit: float = 0.65  # [rad/(N*m*s)] lets peg settle onto true bore axis
    untilt_moment_deadband: float = 0.015  # [N*m]
    max_tilt_rate_rad_s: float = math.radians(15.0)  # [rad/s] rate clamp preventing stiff-servo spikes

    # Leak-free bore-following tilt compliance during INSERT.
    k_rot_insert: float = 0.85  # [rad/(N*m*s)]
    insert_tilt_deadband: float = 0.015  # [N*m]
    max_tilt_rad: float = 0.14  # [rad] (~8 deg)

    # Overrides tuned for sharp-rim tilted docking.
    # Moderate rotational stiffness suppresses dynamic tip-whip across PRE_TILT,
    # TILT_SEARCH, and UN_TILT_ALIGN with zero stiffness-switching spikes.
    impedance_stiffness_contact: tuple[float, ...] | None = (1100.0, 1100.0, 1100.0, 25.0, 25.0, 40.0)
    max_z_admit_down: float = 0.0011
    max_z_push_leash: float = 0.00075
    max_xy_lag_leash: float = 0.0015
    insert_cruise_vel: float = 0.0064
    extra_vel_damping: float = 95.0
    insert_cruise_damp_scale: float = 0.45


class TiltAndAlignPolicy(ForceDockingBase):
    """Active Tilt-and-Align policy targeting chamferless sharp-rim and tilted bores."""

    cfg: TiltAndAlignConfig

    def __init__(self, cfg: TiltAndAlignConfig | None = None) -> None:
        super().__init__(cfg or TiltAndAlignConfig())
        self._tilt_psi: float = 0.0  # active azimuth in (u, v) of lowest leading edge
        self._target_psi: float = 0.0  # target azimuth slewed smoothly to prevent force spikes
        self._tilt_mag: float = 0.0  # active pre-tilt magnitude [rad]
        self._theta_res_u: float = 0.0  # accumulated tilt-admittance residual
        self._theta_res_v: float = 0.0
        self._theta_u: float = 0.0
        self._theta_v: float = 0.0
        self._pretilt_elapsed: float = 0.0
        self._search_elapsed: float = 0.0
        self._untilt_elapsed: float = 0.0
        self._hook_count: int = 0
        self._lose_hook_count: int = 0
        self._contact_edge_w: float | None = None
        self._insert_best_depth: float = 0.0
        self._insert_stall_time: float = 0.0
        self._spiral = ArchimedeanSpiral(
            pitch=self.cfg.spiral_pitch,
            speed=self.cfg.spiral_speed,
            max_radius=self.cfg.max_search_radius,
        )

    def _lowest_edge_w(self, obs: Observation, tip_w: float) -> float:
        """Height of the peg's lowest rim edge along ``+z_T`` (invariant to tilt on a flat plate)."""
        z_tip_T = self._tf.world_to_task_vec(
            -quat_rotate_z(quat_normalize(obs.tcp_quat), 1.0)
        )
        sin_tilt = math.sqrt(max(0.0, 1.0 - min(1.0, float(z_tip_T[2])) ** 2))
        return float(tip_w - self.cfg.peg_radius * sin_tilt)

    def _apply_pretilt_angles(self, mag: float) -> None:
        # Leading edge protrudes furthest toward -z_T along [cos(psi), sin(psi)].
        self._theta_u = -mag * math.sin(self._tilt_psi) + self._theta_res_u
        self._theta_v = mag * math.cos(self._tilt_psi) + self._theta_res_v

    def _command_quat(self) -> np.ndarray:
        return self._tf.compose_swing_twist_tcp_quat(self._theta_u, self._theta_v, 0.0)

    def _on_reset(self, obs: Observation) -> None:
        self._tilt_psi = 0.0
        self._target_psi = 0.0
        self._tilt_mag = 0.0
        self._theta_res_u = 0.0
        self._theta_res_v = 0.0
        self._theta_u = 0.0
        self._theta_v = 0.0
        self._pretilt_elapsed = 0.0
        self._search_elapsed = 0.0
        self._untilt_elapsed = 0.0
        self._hook_count = 0
        self._lose_hook_count = 0
        self._contact_edge_w = None
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0
        self._spiral.reset(np.zeros(2, dtype=np.float64), pitch=self.cfg.spiral_pitch)

    def _on_enter_contact(self, obs: Observation, tip_w: float) -> None:
        self._tip_ref_T[0] = 0.0
        self._tip_ref_T[1] = 0.0
        self._contact_edge_w = self._lowest_edge_w(obs, tip_w)
        self._search_elapsed = 0.0
        self._hook_count = 0
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0
        self._spiral.reset(np.zeros(2, dtype=np.float64), pitch=self.cfg.spiral_pitch)

    def act(self, obs: Observation) -> ActionCommand:
        if not self._initialized:
            self.reset(obs)

        dt = self._step_dt(obs)
        w_tip_T = self._update_wrench(obs)
        fu, fv, fn = float(w_tip_T[0]), float(w_tip_T[1]), float(w_tip_T[2])
        tu_tip, tv_tip = float(w_tip_T[3]), float(w_tip_T[4])
        tip_T = self._estimate_tip_pos_task(obs)
        tip_w = float(tip_T[2])

        if self._state == "APPROACH":
            cmd = self._step_approach(obs)
            if self._state == "TOUCH_DOWN":
                # Insert smooth tip-pivoted PRE_TILT before descending onto sharp rim.
                self._state = "PRE_TILT"
                self._pretilt_elapsed = 0.0
                self._tilt_mag = 0.0
                self._apply_pretilt_angles(0.0)
                self._q_cmd = self._command_quat()
                return self._make_cmd(
                    pos=self._tip_pivot_pos(),
                    quat=self._q_cmd.copy(),
                    stiffness=self.cfg.impedance_stiffness_approach,
                )
            return cmd

        if self._state == "PRE_TILT":
            return self._step_pre_tilt(dt)

        if self._state == "TOUCH_DOWN":
            self._q_cmd = self._command_quat()
            return self._step_touchdown(
                obs,
                fn=fn,
                tip_w=tip_w,
                dt=dt,
                contact_state="TILT_SEARCH",
                quat=self._q_cmd.copy(),
            )

        if self._state == "TILT_SEARCH":
            return self._step_tilt_search(obs, fu=fu, fv=fv, fn=fn, tip_T=tip_T, dt=dt)

        if self._state == "UN_TILT_ALIGN":
            return self._step_untilt_align(
                obs, fu=fu, fv=fv, fn=fn, tu_tip=tu_tip, tv_tip=tv_tip, tip_T=tip_T, dt=dt
            )

        if self._state == "RETRACT_RECOVER":
            return self._step_retract_recover(obs, tip_T=tip_T, fn=fn, dt=dt)

        if self._state == "INSERT":
            return self._step_insert(
                obs, fu=fu, fv=fv, fn=fn, tu_tip=tu_tip, tv_tip=tv_tip, tip_T=tip_T, dt=dt
            )

        return self._step_seated(obs, fn=fn, dt=dt)

    def _step_pre_tilt(self, dt: float) -> ActionCommand:
        self._pretilt_elapsed += dt
        frac = min(1.0, self._pretilt_elapsed / max(self.cfg.pre_tilt_duration, 1e-3))
        self._tilt_mag = frac * float(self.cfg.pre_tilt_rad)
        self._apply_pretilt_angles(self._tilt_mag)
        self._q_cmd = self._command_quat()
        if self._pretilt_elapsed >= self.cfg.pre_tilt_duration + self.cfg.pre_tilt_settle_time:
            self._state = "TOUCH_DOWN"
            self._contact_count = 0
            self._drop_count = 0
        return self._make_cmd(
            pos=self._tip_pivot_pos(),
            quat=self._q_cmd.copy(),
            stiffness=self.cfg.impedance_stiffness_contact,
        )

    def _step_tilt_search(
        self,
        obs: Observation,
        fu: float,
        fv: float,
        fn: float,
        tip_T: np.ndarray,
        dt: float,
    ) -> ActionCommand:
        _ = (fu, fv)
        tip_w = float(tip_T[2])
        edge_w = self._lowest_edge_w(obs, tip_w)
        self._search_elapsed += dt

        edge_ref_w = 0.0 if self._contact_edge_w is None else self._contact_edge_w
        if edge_w < edge_ref_w - self.cfg.hook_drop_threshold:
            self._hook_count += 1
        else:
            self._hook_count = 0

        if self._hook_count >= self.cfg.drop_debounce_steps:
            self._tip_ref_T = tip_T.copy()
            self._untilt_elapsed = 0.0
            self._lose_hook_count = 0
            self._state = "UN_TILT_ALIGN"
            self._q_cmd = self._command_quat()
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

        # Smoothly slew azimuth & re-establish pre-tilt magnitude (no step spikes!).
        if self._search_elapsed >= self.cfg.tilt_flip_timeout:
            self._search_elapsed = 0.0
            self._target_psi += math.pi
            self._spiral.reset(np.zeros(2, dtype=np.float64), pitch=self.cfg.spiral_pitch)

        is_stiff = self._cz_est < self.cfg.rcc_stiff_cz_thresh
        f_uv_norm = math.hypot(fu, fv)
        gate_high = (
            fn > self.cfg.untilt_force_gate_ratio * self.cfg.target_search_force
            or f_uv_norm > self.cfg.untilt_lateral_gate_force
        )
        # Compliance-scaled and force-gated tilt/azimuth updates prevent stiff-servo spikes.
        tilt_rate = (
            self.cfg.stiff_untilt_rate_rad_s if is_stiff else self.cfg.untilt_rate_rad_s
        )
        psi_rate = (
            self.cfg.stiff_psi_slew_rate_rad_s if is_stiff else self.cfg.psi_slew_rate_rad_s
        )
        if gate_high:
            tilt_rate *= 0.2
            psi_rate *= 0.2
        changed_tilt = False
        if self._tilt_mag < self.cfg.pre_tilt_rad - 1e-6:
            self._tilt_mag = min(self.cfg.pre_tilt_rad, self._tilt_mag + tilt_rate * dt)
            changed_tilt = True
        psi_err = self._target_psi - self._tilt_psi
        if abs(psi_err) > 1e-6:
            max_dpsi = psi_rate * dt
            self._tilt_psi += math.copysign(min(abs(psi_err), max_dpsi), psi_err)
            changed_tilt = True
        if changed_tilt:
            self._apply_pretilt_angles(self._tilt_mag)

        if fn < self.cfg.free_drop_force_thresh:
            self._free_drop_count += 1
        else:
            self._free_drop_count = 0
        over_hole = self._free_drop_count >= self.cfg.free_drop_debounce_steps

        uv_lag = float(np.linalg.norm(self._tip_ref_T[:2] - tip_T[:2]))
        dipping = edge_w < edge_ref_w - 0.00005
        if uv_lag > 0.9 * self.cfg.max_xy_lag_leash:
            speed_scale = 0.1
        elif over_hole or dipping:
            speed_scale = 0.10
        elif is_stiff:
            speed_scale = self.cfg.stiff_search_speed_scale
        else:
            speed_scale = 1.0

        sp_uv = self._spiral.step(dt, speed_scale=speed_scale)
        err_uv = sp_uv - self._tip_ref_T[:2]
        en = float(np.linalg.norm(err_uv))
        max_step = self.cfg.spiral_speed * max(speed_scale, 0.10) * dt
        if en > max_step and en > 1e-9:
            err_uv = err_uv * (max_step / en)
        next_uv = self._tip_ref_T[:2] + err_uv

        delta_uv = next_uv - tip_T[:2]
        d_norm = float(np.linalg.norm(delta_uv))
        if d_norm > self.cfg.max_xy_lag_leash:
            next_uv = tip_T[:2] + delta_uv * (self.cfg.max_xy_lag_leash / d_norm)
        self._tip_ref_T[0] = float(next_uv[0])
        self._tip_ref_T[1] = float(next_uv[1])

        self._step_axial_contact_admittance(
            tip_w=tip_w,
            fn=fn,
            target_force=self.cfg.target_search_force,
            over_hole=over_hole,
            dt=dt,
            allow_downward_update=not (self._tilt_mag > math.radians(1.0) and f_uv_norm > 1.0),
        )
        self._q_cmd = self._command_quat()
        return self._make_cmd(
            pos=self._tip_pivot_pos(),
            quat=self._q_cmd.copy(),
            wrench=self._damping_wrench(obs),
            stiffness=self.cfg.impedance_stiffness_contact,
        )

    def _step_untilt_align(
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
        edge_w = self._lowest_edge_w(obs, tip_w)
        self._untilt_elapsed += dt
        edge_ref_w = 0.0 if self._contact_edge_w is None else self._contact_edge_w

        # Guard against unhooking while straightening around tip (invariant to tilt on flat plate).
        if (
            edge_w > edge_ref_w - self.cfg.untilt_lose_hook_tol
            and fn > 0.45
            and self._untilt_elapsed > 0.25
        ):
            self._lose_hook_count += 1
        else:
            self._lose_hook_count = 0

        if self._lose_hook_count >= 6:
            # Smoothly transition back to TILT_SEARCH (do NOT snap _tilt_mag instantaneously!).
            self._target_psi += 0.5 * math.pi
            self._theta_res_u = 0.0
            self._theta_res_v = 0.0
            self._hook_count = 0
            self._lose_hook_count = 0
            self._tip_ref_T = tip_T.copy()
            self._state = "TILT_SEARCH"
            self._q_cmd = self._command_quat()
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

        # Compliance-scaled and force-gated un-tilting prevents hammering sharp rim on DiffIK.
        is_stiff = self._cz_est < self.cfg.rcc_stiff_cz_thresh
        f_uv_norm = math.hypot(fu, fv)
        gate_high = (
            fn > self.cfg.untilt_force_gate_ratio * self.cfg.untilt_target_force
            or f_uv_norm > self.cfg.untilt_lateral_gate_force
        )
        untilt_rate = (
            self.cfg.stiff_untilt_rate_rad_s if is_stiff else self.cfg.untilt_rate_rad_s
        )
        if gate_high:
            untilt_rate = 0.35 * untilt_rate
        self._tilt_mag = max(0.0, self._tilt_mag - untilt_rate * dt)
        self._apply_pretilt_angles(self._tilt_mag)

        # Gentle lateral bias toward caught leading edge + chamfer/rim lateral compliance.
        bias_scale = self.cfg.stiff_untilt_bias_scale if is_stiff else 1.0
        max_xy_v = 0.0012 if is_stiff else 0.0018
        vu = bias_scale * self.cfg.untilt_bias_vel * math.cos(self._tilt_psi) + 0.0018 * fu
        vv = bias_scale * self.cfg.untilt_bias_vel * math.sin(self._tilt_psi) + 0.0018 * fv
        v_norm = math.hypot(vu, vv)
        if v_norm > max_xy_v:
            vu *= max_xy_v / v_norm
            vv *= max_xy_v / v_norm
        next_uv = self._tip_ref_T[:2] + np.array([vu * dt, vv * dt], dtype=np.float64)
        delta_uv = next_uv - tip_T[:2]
        d_norm = float(np.linalg.norm(delta_uv))
        if d_norm > self.cfg.max_xy_lag_leash:
            next_uv = tip_T[:2] + delta_uv * (self.cfg.max_xy_lag_leash / d_norm)
        self._tip_ref_T[0] = float(next_uv[0])
        self._tip_ref_T[1] = float(next_uv[1])

        self._step_axial_contact_admittance(
            tip_w=tip_w,
            fn=fn,
            target_force=self.cfg.untilt_target_force,
            over_hole=False,
            dt=dt,
            allow_downward_update=False,
        )

        # Continuous deadzone + rate-clamped tilt compliance against residual rim/wall torque.
        max_rot_rate = (
            min(self.cfg.max_tilt_rate_rad_s, math.radians(8.0))
            if is_stiff
            else self.cfg.max_tilt_rate_rad_s
        )
        dz_tu = _deadzone(tu_tip, self.cfg.untilt_moment_deadband)
        dz_tv = _deadzone(tv_tip, self.cfg.untilt_moment_deadband)
        if dz_tu != 0.0:
            ru = float(np.clip(self.cfg.untilt_k_rot_admit * dz_tu, -max_rot_rate, max_rot_rate))
            self._theta_res_u = float(
                np.clip(self._theta_res_u + ru * dt, -self.cfg.max_tilt_rad, self.cfg.max_tilt_rad)
            )
        if dz_tv != 0.0:
            rv = float(np.clip(self.cfg.untilt_k_rot_admit * dz_tv, -max_rot_rate, max_rot_rate))
            self._theta_res_v = float(
                np.clip(self._theta_res_v + rv * dt, -self.cfg.max_tilt_rad, self.cfg.max_tilt_rad)
            )
        self._apply_pretilt_angles(self._tilt_mag)
        self._q_cmd = self._command_quat()

        if (
            self._tilt_mag <= self.cfg.untilt_aligned_tol_rad
            or self._untilt_elapsed >= self.cfg.untilt_timeout
        ):
            self._tip_ref_T = tip_T.copy()
            edge_depth_now = max(0.0, edge_ref_w - edge_w)
            est_depth_now = max(edge_depth_now, self._est_depth(tip_w))
            if (
                edge_depth_now >= self.cfg.untilt_confirm_depth
                or (
                    self._tilt_mag <= math.radians(1.0)
                    and edge_depth_now >= self.cfg.untilt_confirm_min_depth
                )
            ):
                # Re-anchor _contact_w to flat-plate height _contact_edge_w once entering bore.
                if self._contact_edge_w is not None:
                    self._contact_w = self._contact_edge_w
                self._seated_count = 0
                self._insert_best_depth = est_depth_now
                self._insert_stall_time = 0.0
                self._reset_wedge_state(est_depth_now)
                self._on_enter_insert(obs, tip_w, 0.0)
                self._state = "INSERT"
                return self._make_cmd(
                    pos=self._tip_pivot_pos(),
                    quat=self._q_cmd.copy(),
                    wrench=self._damping_wrench(obs),
                    stiffness=self.cfg.impedance_stiffness_insert,
                )
            # False hook (did not achieve bore entry): resume TILT_SEARCH smoothly.
            self._target_psi += 0.5 * math.pi
            self._theta_res_u = 0.0
            self._theta_res_v = 0.0
            self._hook_count = 0
            self._lose_hook_count = 0
            self._state = "TILT_SEARCH"
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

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
        est_depth = self._est_depth(float(tip_T[2]))
        active_leash = self._adaptive_z_leash(0.0020, self.cfg.insert_entry_leash_force_cap)
        pegged = (float(tip_T[2]) - float(self._tip_ref_T[2])) >= 0.85 * active_leash
        # Shallow false-trigger recovery guard: also catches starved-leash stalls (fn < 1.2 N).
        if est_depth > self._insert_best_depth + 0.00015:
            self._insert_best_depth = est_depth
            self._insert_stall_time = 0.0
        elif est_depth < self.cfg.insert_false_trigger_depth and (fn > 0.35 or pegged):
            self._insert_stall_time += dt
        else:
            self._insert_stall_time = 0.0

        if (
            est_depth < self.cfg.insert_false_trigger_depth
            and self._insert_stall_time >= self.cfg.insert_false_trigger_timeout
        ):
            self._tip_ref_T = tip_T.copy()
            self._target_psi += 0.5 * math.pi
            self._theta_res_u = 0.0
            self._theta_res_v = 0.0
            self._hook_count = 0
            self._lose_hook_count = 0
            self._insert_stall_time = 0.0
            self._state = "TILT_SEARCH"
            self._q_cmd = self._command_quat()
            return self._make_cmd(
                pos=self._tip_pivot_pos(),
                quat=self._q_cmd.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self.cfg.impedance_stiffness_contact,
            )

        if est_depth >= 0.0005 and fn > 0.6 and self.cfg.k_rot_insert > 0.0:
            dz_tu = _deadzone(tu_tip, self.cfg.insert_tilt_deadband)
            dz_tv = _deadzone(tv_tip, self.cfg.insert_tilt_deadband)
            max_rot_rate = (
                min(self.cfg.max_tilt_rate_rad_s, math.radians(8.0))
                if self._cz_est < self.cfg.rcc_stiff_cz_thresh
                else self.cfg.max_tilt_rate_rad_s
            )
            if dz_tu != 0.0:
                ru = float(np.clip(self.cfg.k_rot_insert * dz_tu, -max_rot_rate, max_rot_rate))
                self._theta_u = float(
                    np.clip(self._theta_u + ru * dt, -self.cfg.max_tilt_rad, self.cfg.max_tilt_rad)
                )
            if dz_tv != 0.0:
                rv = float(np.clip(self.cfg.k_rot_insert * dz_tv, -max_rot_rate, max_rot_rate))
                self._theta_v = float(
                    np.clip(self._theta_v + rv * dt, -self.cfg.max_tilt_rad, self.cfg.max_tilt_rad)
                )
        self._q_cmd = self._command_quat()

        return self._step_insert_core(
            obs=obs,
            fu=fu,
            fv=fv,
            fn=fn,
            tip_T=tip_T,
            dt=dt,
            quat=self._q_cmd.copy(),
            tu_tip=tu_tip,
            tv_tip=tv_tip,
        )
