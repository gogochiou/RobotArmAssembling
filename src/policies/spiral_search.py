"""Phase 3 Baseline 1: Pure force-feedback Archimedean spiral search docking policy.

Strictly blind (no vision): inherits shared sensing, approach, touchdown,
compliance-scaled axial admittance/leash, 3-stage insertion, and seating from
:class:`ForceDockingBase`, adding:
- Constant-arc-speed :class:`ArchimedeanSpiral` contact search with gentle
  axial preload and chamfer-snag lateral force relief.
- Local chamfer-lip micro-orbit recovery during shallow insertion stiction.

State machine:
    ``APPROACH`` -> ``TOUCH_DOWN`` -> ``SPIRAL_SEARCH`` -> ``INSERT`` -> ``SEATED``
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

SpiralState = Literal["APPROACH", "TOUCH_DOWN", "SPIRAL_SEARCH", "INSERT", "SEATED"]

__all__ = ["SpiralSearchConfig", "SpiralSearchPolicy", "SpiralState", "WrenchSource"]


@dataclass
class SpiralSearchConfig(ForceDockingConfig):
    """Configuration for :class:`SpiralSearchPolicy`."""

    # SPIRAL_SEARCH stage (gentle constant-speed Archimedean spiral + Fz preload).
    target_search_force: float = 0.90  # [N] gentle preload minimizing friction & snap-in impulse
    spiral_pitch: float = 0.0015  # [m/rev] radial pitch (< ~2 mm chamfer capture radius)
    spiral_speed: float = 0.00145  # [m/s] gentle arc speed keeping all 500 Hz peaks < 15 N
    max_search_radius: float = 0.0095  # [m] covers +-5 mm corners (r_max = 7.07 mm) with margin
    search_drop_threshold: float = 0.00018  # [m] chamfer drop below contact_z -> INSERT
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
    """Pure force-feedback Archimedean spiral search peg-in-hole baseline policy."""

    cfg: SpiralSearchConfig

    def __init__(self, cfg: SpiralSearchConfig | None = None) -> None:
        super().__init__(cfg or SpiralSearchConfig())
        self._spiral = ArchimedeanSpiral(
            pitch=self.cfg.spiral_pitch,
            speed=self.cfg.spiral_speed,
            max_radius=self.cfg.max_search_radius,
        )
        # Local chamfer-lip stiction recovery spiral during shallow INSERT.
        self._insert_best_depth: float = 0.0
        self._insert_stall_time: float = 0.0
        self._insert_orbit = ArchimedeanSpiral(pitch=0.0009, speed=0.0016, max_radius=0.0018)

    def _on_reset(self, obs: Observation) -> None:
        self._spiral.reset(self._nominal_hole_pos[:2], pitch=self.cfg.spiral_pitch)
        self._insert_best_depth = 0.0
        self._insert_stall_time = 0.0
        self._insert_orbit.reset(self._nominal_hole_pos[:2])

    def _on_enter_contact(self, obs: Observation, tip_z: float) -> None:
        self._pos_ref[0] = float(self._nominal_hole_pos[0])
        self._pos_ref[1] = float(self._nominal_hole_pos[1])
        self._spiral.reset(self._nominal_hole_pos[:2], pitch=self.cfg.spiral_pitch)

    def _on_enter_insert(self, obs: Observation, tip_z: float, mouth_z: float) -> None:
        self._insert_best_depth = max(0.0, mouth_z - tip_z)
        self._insert_stall_time = 0.0
        self._insert_orbit.reset(obs.tcp_pos[:2])

    def act(self, obs: Observation) -> ActionCommand:
        if not self._initialized:
            self.reset(obs)

        dt = self._step_dt(obs)
        wrench = self._update_wrench(obs)
        fx, fy, fz = float(wrench[0]), float(wrench[1]), float(wrench[2])

        tip_z = float(self._estimate_tip_pos(obs)[2])
        mouth_z = float(self._nominal_hole_pos[2])

        if self._state == "APPROACH":
            return self._step_approach(obs)

        if self._state == "TOUCH_DOWN":
            return self._step_touchdown(
                obs, fz=fz, tip_z=tip_z, mouth_z=mouth_z, dt=dt, contact_state="SPIRAL_SEARCH"
            )

        if self._state == "SPIRAL_SEARCH":
            return self._step_spiral_search(obs, fx=fx, fy=fy, fz=fz, tip_z=tip_z, mouth_z=mouth_z, dt=dt)

        if self._state == "INSERT":
            return self._step_insert(obs, fx=fx, fy=fy, fz=fz, tip_z=tip_z, mouth_z=mouth_z, dt=dt)

        return self._step_seated(obs, fz=fz, dt=dt)

    def _step_spiral_search(
        self,
        obs: Observation,
        fx: float,
        fy: float,
        fz: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
    ) -> ActionCommand:
        drop_ref_z = min(self._contact_z, mouth_z + 0.0005)
        if tip_z < drop_ref_z - self.cfg.search_drop_threshold:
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
                quat=self._q_target.copy(),
                wrench=self._damping_wrench(obs),
                stiffness=self._stiffness_array(self.cfg.impedance_stiffness_insert),
            )

        if fz < self.cfg.free_drop_force_thresh:
            self._free_drop_count += 1
        else:
            self._free_drop_count = 0
        over_hole = self._free_drop_count >= self.cfg.free_drop_debounce_steps

        # Detect lateral chamfer snag (especially under stiff position-mode DiffIK):
        # if lateral or axial force spikes above flat-rim sliding levels, yield laterally
        # toward F_xy so the peg slides down the chamfer instead of wedging outward.
        f_xy_norm = math.hypot(fx, fy)
        chamfer_snag = (
            f_xy_norm > self.cfg.search_chamfer_force_relief_thresh
            or fz > self.cfg.search_chamfer_fz_relief_thresh
        )

        if chamfer_snag and f_xy_norm > 0.2:
            vx = self.cfg.search_chamfer_xy_compliance * fx
            vy = self.cfg.search_chamfer_xy_compliance * fy
            v_norm = math.hypot(vx, vy)
            v_cap = max(self.cfg.spiral_speed, 0.0020)
            if v_norm > v_cap:
                vx *= v_cap / v_norm
                vy *= v_cap / v_norm
            next_xy = self._pos_ref[:2] + np.array([vx * dt, vy * dt], dtype=np.float64)
        else:
            xy_lag = float(np.linalg.norm(self._pos_ref[:2] - obs.tcp_pos[:2]))
            dipping = tip_z < drop_ref_z - 0.00008
            if xy_lag > 0.9 * self.cfg.max_xy_lag_leash:
                speed_scale = 0.1
            elif over_hole or dipping:
                speed_scale = 0.2
            else:
                speed_scale = 1.0

            sp_xy = self._spiral.step(dt, speed_scale=speed_scale)
            err_xy = sp_xy - self._pos_ref[:2]
            en = float(np.linalg.norm(err_xy))
            max_step = self.cfg.spiral_speed * max(speed_scale, 0.25) * dt
            if en > max_step and en > 1e-9:
                err_xy = err_xy * (max_step / en)
            next_xy = self._pos_ref[:2] + err_xy

        delta_xy = next_xy - obs.tcp_pos[:2]
        d_norm = float(np.linalg.norm(delta_xy))
        if d_norm > self.cfg.max_xy_lag_leash:
            next_xy = obs.tcp_pos[:2] + delta_xy * (self.cfg.max_xy_lag_leash / d_norm)
        self._pos_ref[0] = float(next_xy[0])
        self._pos_ref[1] = float(next_xy[1])

        self._step_axial_contact_admittance(
            tcp_z=float(obs.tcp_pos[2]),
            fz=fz,
            target_force=self.cfg.target_search_force,
            over_hole=over_hole,
            dt=dt,
        )

        return ActionCommand(
            mode="pose",
            pos=self._pos_ref.copy(),
            quat=self._q_target.copy(),
            wrench=self._damping_wrench(obs),
            stiffness=self._stiffness_array(self.cfg.impedance_stiffness_contact),
        )

    def _step_insert(
        self,
        obs: Observation,
        fx: float,
        fy: float,
        fz: float,
        tip_z: float,
        mouth_z: float,
        dt: float,
    ) -> ActionCommand:
        est_depth = max(0.0, mouth_z - tip_z)

        # Chamfer-lip stiction recovery: if stuck in chamfer entry (< 2.5 mm) under
        # vertical contact without depth progress, gently micro-orbit to break stiction.
        if est_depth > self._insert_best_depth + 0.00015:
            self._insert_best_depth = est_depth
            self._insert_stall_time = 0.0
        elif est_depth < self.cfg.insert_entry_depth and fz > 1.5:
            self._insert_stall_time += dt
        else:
            self._insert_stall_time = 0.0

        extra_xy = (0.0, 0.0)
        if est_depth < self.cfg.insert_entry_depth and self._insert_stall_time > 0.35:
            target_xy = self._insert_orbit.step(dt)
            err_xy = target_xy - self._pos_ref[:2]
            en = float(np.linalg.norm(err_xy))
            if en > 1e-9:
                v_orbit = min(0.0016, en / max(dt, 1e-3))
                extra_xy = (float(v_orbit * err_xy[0] / en), float(v_orbit * err_xy[1] / en))

        return self._step_insert_core(
            obs=obs,
            fx=fx,
            fy=fy,
            fz=fz,
            tip_z=tip_z,
            mouth_z=mouth_z,
            dt=dt,
            extra_xy_vel=extra_xy,
        )
