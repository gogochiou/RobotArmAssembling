"""Coordinate-free SE(3) Baseline 1: Archimedean spiral search docking policy.

Strictly blind (no vision): operates purely inside the nominal Task Frame
tangent plane ``(u, v)`` around ``(0, 0)``, emitting Tip-Pivot world poses,
``task_quat``, and ``compliance_offset_local``.

State machine:
    ``APPROACH`` -> ``TOUCH_DOWN`` -> ``SPIRAL_SEARCH`` -> ``INSERT``
    (with optional ``RETRACT_RECOVER``) -> ``SEATED``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand
from envs.base_arm_env import Observation
from policies.docking_common import (
    ArchimedeanSpiral,
    ForceDockingBase,
    ForceDockingConfig,
    WrenchSource,
)

SpiralState = Literal[
    "APPROACH", "TOUCH_DOWN", "SPIRAL_SEARCH", "INSERT", "RETRACT_RECOVER", "SEATED"
]

__all__ = ["SpiralSearchConfig", "SpiralSearchPolicy", "SpiralState", "WrenchSource"]


@dataclass
class SpiralSearchConfig(ForceDockingConfig):
    """Configuration for :class:`SpiralSearchPolicy`."""

    # SPIRAL_SEARCH stage (gentle constant-speed Archimedean spiral + fn preload).
    target_search_force: float = 0.90  # [N] gentle preload minimizing friction & snap-in impulse
    spiral_pitch: float = 0.0015  # [m/rev] radial pitch (< ~2 mm chamfer capture radius)
    spiral_speed: float = 0.00145  # [m/s] gentle arc speed keeping all 500 Hz peaks < 15 N
    max_search_radius: float = 0.0095  # [m] covers +-5 mm corners (r_max = 7.07 mm) with margin
    search_drop_threshold: float = 0.00018  # [m] chamfer drop below contact_w -> INSERT
    search_chamfer_force_relief_thresh: float = 1.8  # [N] lateral snag force triggering relief
    search_chamfer_fz_relief_thresh: float = 2.8  # [N] axial snag force triggering relief
    search_chamfer_xy_compliance: float = 0.0016  # [m/(N*s)] lateral relief preventing DiffIK wedging

    # Overrides tuned specifically for blind spiral search.
    max_z_admit_down: float = 0.0010
    max_z_push_leash: float = 0.00080
    max_xy_lag_leash: float = 0.0014
    hole_drop_vel: float = 0.0012
    insert_cruise_vel: float = 0.0062
    extra_vel_damping: float = 105.0
    insert_cruise_damp_scale: float = 0.50


class SpiralSearchPolicy(ForceDockingBase):
    """Coordinate-free Archimedean spiral search peg-in-hole baseline policy."""

    cfg: SpiralSearchConfig

    def __init__(self, cfg: SpiralSearchConfig | None = None) -> None:
        super().__init__(cfg or SpiralSearchConfig())
        self._spiral = ArchimedeanSpiral(
            pitch=self.cfg.spiral_pitch,
            speed=self.cfg.spiral_speed,
            max_radius=self.cfg.max_search_radius,
        )
        self._insert_best_depth: float = 0.0
        self._insert_stall_time: float = 0.0
        self._insert_orbit = ArchimedeanSpiral(pitch=0.0009, speed=0.0016, max_radius=0.0018)

    def _on_reset(self, obs: Observation) -> None:
        self._spiral.reset(np.zeros(2, dtype=np.float64), pitch=self.cfg.spiral_pitch)
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0
        self._insert_orbit.reset(np.zeros(2, dtype=np.float64))

    def _on_enter_contact(self, obs: Observation, tip_w: float) -> None:
        self._tip_ref_T[0] = 0.0
        self._tip_ref_T[1] = 0.0
        self._spiral.reset(np.zeros(2, dtype=np.float64), pitch=self.cfg.spiral_pitch)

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
        self._insert_orbit.reset(self._estimate_tip_pos_task(obs)[:2])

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
            return self._step_approach(obs)

        if self._state == "TOUCH_DOWN":
            return self._step_touchdown(
                obs, fn=fn, tip_w=tip_w, dt=dt, contact_state="SPIRAL_SEARCH"
            )

        if self._state == "SPIRAL_SEARCH":
            return self._step_spiral_search(obs, fu=fu, fv=fv, fn=fn, tip_T=tip_T, dt=dt)

        if self._state == "RETRACT_RECOVER":
            return self._step_retract_recover(obs, tip_T=tip_T, fn=fn, dt=dt)

        if self._state == "INSERT":
            return self._step_insert(
                obs, fu=fu, fv=fv, fn=fn, tip_T=tip_T, tu_tip=tu_tip, tv_tip=tv_tip, dt=dt
            )

        return self._step_seated(obs, fn=fn, dt=dt)

    def _step_spiral_search(
        self,
        obs: Observation,
        fu: float,
        fv: float,
        fn: float,
        tip_T: np.ndarray,
        dt: float,
    ) -> ActionCommand:
        tip_w = float(tip_T[2])
        if self._contact_w is not None and self.cfg.expected_axial_uncertainty > 0.0:
            drop_ref_w = self._contact_w
        else:
            drop_ref_w = min(0.0 if self._contact_w is None else self._contact_w, 0.0005)
        if tip_w < drop_ref_w - self.cfg.search_drop_threshold:
            self._drop_count += 1
        else:
            self._drop_count = 0

        if self._drop_count >= self.cfg.drop_debounce_steps:
            self._tip_ref_T = tip_T.copy()
            self._seated_count = 0
            self._reset_wedge_state(self._est_depth(tip_w))
            self._on_enter_insert(obs, tip_w, 0.0)
            self._state = "INSERT"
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

        f_uv_norm = math.hypot(fu, fv)
        chamfer_snag = (
            f_uv_norm > self.cfg.search_chamfer_force_relief_thresh
            or fn > self.cfg.search_chamfer_fz_relief_thresh
        )

        if chamfer_snag and f_uv_norm > 0.2:
            vu = self.cfg.search_chamfer_xy_compliance * fu
            vv = self.cfg.search_chamfer_xy_compliance * fv
            v_norm = math.hypot(vu, vv)
            v_cap = max(self.cfg.spiral_speed, 0.0020)
            if v_norm > v_cap:
                vu *= v_cap / v_norm
                vv *= v_cap / v_norm
            next_uv = self._tip_ref_T[:2] + np.array([vu * dt, vv * dt], dtype=np.float64)
        else:
            uv_lag = float(np.linalg.norm(self._tip_ref_T[:2] - tip_T[:2]))
            dipping = tip_w < drop_ref_w - 0.00008
            if uv_lag > 0.9 * self.cfg.max_xy_lag_leash:
                speed_scale = 0.1
            elif over_hole or dipping:
                speed_scale = 0.2
            else:
                speed_scale = 1.0

            sp_uv = self._spiral.step(dt, speed_scale=speed_scale)
            err_uv = sp_uv - self._tip_ref_T[:2]
            en = float(np.linalg.norm(err_uv))
            max_step = self.cfg.spiral_speed * max(speed_scale, 0.25) * dt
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
        tip_T: np.ndarray,
        tu_tip: float,
        tv_tip: float,
        dt: float,
    ) -> ActionCommand:
        est_depth = self._est_depth(float(tip_T[2]))

        if est_depth > self._insert_best_depth + 0.00015:
            self._insert_best_depth = est_depth
            self._insert_stall_time = 0.0
        elif est_depth < self.cfg.insert_entry_depth and fn > 1.5:
            self._insert_stall_time += dt
        else:
            self._insert_stall_time = 0.0

        extra_uv = (0.0, 0.0)
        if est_depth < self.cfg.insert_entry_depth and self._insert_stall_time > 0.35:
            target_uv = self._insert_orbit.step(dt)
            err_uv = target_uv - self._tip_ref_T[:2]
            en = float(np.linalg.norm(err_uv))
            if en > 1e-9:
                v_orbit = min(0.0016, en / max(dt, 1e-3))
                extra_uv = (float(v_orbit * err_uv[0] / en), float(v_orbit * err_uv[1] / en))

        return self._step_insert_core(
            obs=obs,
            fu=fu,
            fv=fv,
            fn=fn,
            tip_T=tip_T,
            dt=dt,
            extra_uv_vel=extra_uv,
            tu_tip=tu_tip,
            tv_tip=tv_tip,
        )
