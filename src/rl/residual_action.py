"""Residual action adapter with two-stage smooth base and Passive VICES (Rev 1.2).

Maps normalized RL actions (``6-d`` fixed stiffness or ``10-d`` Passive VICES)
to tip-pivoted Task-Frame :class:`controllers.base.ActionCommand` targets for
torque-mode impedance controllers (``impedance_se3`` / ``impedance``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from controllers.base import ActionCommand, BaseController
from controllers.math_utils import (
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_to_rotvec,
    rotvec_to_quat,
    swing_twist_axis,
)
from controllers.task_frame import TaskFrame

ActionMode = Literal["pose6d", "vices10d"]
BaseMode = Literal["compliant_axial", "zero", "spiral_compliant"]

_Z_UNIT = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def validate_controller(ctrl: BaseController) -> None:
    """Ensure Phase 6 RL is paired strictly with a torque-mode impedance controller."""
    mode = getattr(ctrl, "actuation_mode", None)
    if mode != "torque":
        raise ValueError(
            f"Phase 6 RL requires a torque-mode impedance controller (actuation_mode='torque'), "
            f"got {type(ctrl).__name__} with actuation_mode={mode!r}. "
            "Position-servo DiffIK ignores cmd.stiffness and causes unsafe contact forces."
        )


@dataclass
class ResidualActionConfig:
    """Parameters for :class:`ResidualActionAdapter` (Rev 1.2 Section 4.2)."""

    action_mode: ActionMode = "vices10d"
    base_mode: BaseMode = "compliant_axial"
    dt: float = 0.02
    exposed_length: float = 0.035
    hole_depth: float = 0.025

    # Two-stage smooth CompliantAxialBase velocities [m/s] (aligned with ForceDockingBase).
    base_vel_approach: float = 0.0080  # free-air fast approach while w_tip > unc + slow_margin
    approach_slow_margin: float = 0.0038  # [m] accounts for ~2.3 mm damped spring lag at 8 mm/s
    base_vel_touch: float = 0.0015  # d_rel < 2.0 mm near rim (touchdown peak < 10 N)
    base_vel_cruise: float = 0.0045  # 2.0 mm <= d_rel < 0.92 * hole_depth
    base_vel_final: float = 0.0012  # near hole bottom soft landing
    touch_to_cruise_depth: float = 0.0020
    cruise_to_final_ratio: float = 0.92

    # Calibrated residual step amplitudes (per 50 Hz step, 20 ms).
    delta_uv: float = 0.00055  # [m/step] (±27.5 mm/s)
    delta_w: float = 0.00040  # [m/step] (±20.0 mm/s)
    touch_down_delta_w: float | None = 0.000024  # [m/step] pre-entry downward cap (<=2.7 mm/s -> <12.5 N)
    delta_tilt: float = math.radians(0.4)  # [rad/step] (±20 deg/s)
    delta_yaw: float = math.radians(1.2)  # [rad/step] (±60 deg/s)

    # Tip-Ref Leash & Workspace Safety Box in nominal Task Frame.
    leash_uv: float = 0.0035  # [m]
    leash_w: float = 0.0025  # [m]
    box_uv: float = 0.012  # [m]
    box_w_top: float = 0.010  # [m]
    box_w_bottom_margin: float = 0.005  # [m] bottom = -(hole_depth + margin)

    # Swing x Twist cumulative angle clamps [rad].
    max_tilt: float = math.radians(8.0)
    max_yaw: float = math.radians(25.0)

    # Passive VICES log-stiffness bounds & first-order LPF coefficient.
    k_uv_bounds: tuple[float, float] = (150.0, 1000.0)
    k_n_bounds: tuple[float, float] = (300.0, 1100.0)
    k_tilt_bounds: tuple[float, float] = (18.0, 65.0)
    k_yaw_bounds: tuple[float, float] = (18.0, 55.0)
    stiffness_lpf_alpha: float = 0.30
    pose6d_fixed_stiffness: tuple[float, float, float, float] | None = None

    # Opt-in Task-Frame phase-interleaved Archimedean spiral prior (base_mode="spiral_compliant").
    # Anchored at the contact-latch point ``_spiral_latched_uv`` (zero drift!).
    # Pass 1 sweeps outward at ``spiral_pitch``; Pass 2 returns inward while smoothly
    # ramping a +0.5 * pitch interleave offset (zero turnaround jump, < 1 mm effective spacing).
    spiral_pitch: float = 0.00160  # [m/rev] pass-1 spacing; interleaved pass-2 is 0.80 mm
    spiral_speed: float = 0.012  # [m/s] silky low-chatter glide (< 16 N rim p95F)
    spiral_max_radius: float = 0.0070  # [m] covers ±5 mm corner inside ±12 mm box
    spiral_max_dtheta: float = 0.22  # [rad/step] eliminates 99 deg initial jump at theta=0
    spiral_hole_enter_depth: float = 0.00100  # [m] strictly above ±3.5° diagonal rim slope (0.61 mm)
    spiral_hole_exit_depth: float = 0.00055  # [m] hysteresis to resume if popped back onto rim
    spiral_hole_debounce_steps: int = 2  # consecutive steps below enter depth before locking hole
    spiral_lag_start: float = 0.0018  # [m] throttle phase advance smoothly under high-mu lag
    spiral_lag_full: float = 0.0031  # [m] pause phase advance right before 3.5 mm leash
    spiral_rim_preload: float = 0.0012  # [m] gentle ~0.7 N rim glide (low friction & chatter)
    spiral_rim_uv_scale: float = 0.35  # bound RL lateral residual during rim glide
    spiral_max_res_drift: float = 0.0025  # [m] leash anchored spiral center drift relative to latch
    spiral_hole_center_gain: float = 0.25  # relax lateral spring lag onto tip once in hole
    spiral_approach_slow_margin: float = 0.0028  # [m] shorter free-air crawl (touchdown < 11 N)
    spiral_base_vel_touch: float = 0.0018  # [m/s] soft latch staying < 10 N

    def __post_init__(self) -> None:
        if self.action_mode not in ("pose6d", "vices10d"):
            raise ValueError(
                f"action_mode must be 'pose6d' or 'vices10d', got {self.action_mode!r}."
            )
        if self.base_mode not in ("compliant_axial", "zero", "spiral_compliant"):
            raise ValueError(
                f"base_mode must be 'compliant_axial', 'zero', or 'spiral_compliant', "
                f"got {self.base_mode!r}."
            )
        if not (0.0 < self.stiffness_lpf_alpha <= 1.0):
            raise ValueError(
                f"stiffness_lpf_alpha must lie in (0, 1], got {self.stiffness_lpf_alpha}."
            )
        for name, bounds in (
            ("k_uv_bounds", self.k_uv_bounds),
            ("k_n_bounds", self.k_n_bounds),
            ("k_tilt_bounds", self.k_tilt_bounds),
            ("k_yaw_bounds", self.k_yaw_bounds),
        ):
            lo, hi = bounds
            if lo <= 0.0 or hi < lo:
                raise ValueError(f"{name} must satisfy 0 < lo <= hi, got {bounds!r}.")
        if self.leash_uv <= 0.0 or self.leash_w <= 0.0:
            raise ValueError("leash_uv and leash_w must be positive.")
        if self.exposed_length <= 0.0 or self.hole_depth <= 0.0:
            raise ValueError("exposed_length and hole_depth must be positive.")

    @property
    def action_dim(self) -> int:
        return 6 if self.action_mode == "pose6d" else 10


class ResidualActionAdapter:
    """Integrates bounded residual actions + Passive VICES in Task Frame ``F_T``."""

    def __init__(self, cfg: ResidualActionConfig | None = None) -> None:
        self.cfg = cfg or ResidualActionConfig()
        self._init_stiffness_params()

        self._tf: TaskFrame = TaskFrame(np.zeros(3, dtype=np.float64))
        self._exposed_length: float = float(self.cfg.exposed_length)
        self._hole_depth: float = float(self.cfg.hole_depth)
        self._tip_ref_T: np.ndarray = np.zeros(3, dtype=np.float64)
        self._theta_u: float = 0.0
        self._theta_v: float = 0.0
        self._theta_n: float = 0.0
        self._q_tip_ref_W: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._log_k_eff: np.ndarray = self._log_k_base.copy()
        self._stiffness_scale: np.ndarray = np.ones(4, dtype=np.float64)
        self._prev_action: np.ndarray = np.zeros(10, dtype=np.float64)

        # Strictly no-vision Task-Frame spiral prior state (active only when base_mode="spiral_compliant").
        self._spiral_latched_uv: np.ndarray | None = None
        self._spiral_in_hole: bool = False
        self._spiral_hole_count: int = 0
        self._spiral_theta: float = 0.0
        self._spiral_dir: float = 1.0
        self._spiral_interleave: bool = False
        self._spiral_offset_curr: float = 0.0
        self._spiral_res_uv: np.ndarray = np.zeros(2, dtype=np.float64)

    def _init_stiffness_params(self) -> None:
        lo = np.array(
            [
                self.cfg.k_uv_bounds[0],
                self.cfg.k_n_bounds[0],
                self.cfg.k_tilt_bounds[0],
                self.cfg.k_yaw_bounds[0],
            ],
            dtype=np.float64,
        )
        hi = np.array(
            [
                self.cfg.k_uv_bounds[1],
                self.cfg.k_n_bounds[1],
                self.cfg.k_tilt_bounds[1],
                self.cfg.k_yaw_bounds[1],
            ],
            dtype=np.float64,
        )
        self._log_k_lo = np.log(lo)
        self._log_k_hi = np.log(hi)
        self._log_k_base = 0.5 * (self._log_k_lo + self._log_k_hi)  # geometric mean
        self._beta = np.maximum(0.5 * (self._log_k_hi - self._log_k_lo), 1e-9)
        if self.cfg.pose6d_fixed_stiffness is None:
            self._log_k_fixed = self._log_k_base.copy()
        else:
            fixed = np.asarray(self.cfg.pose6d_fixed_stiffness, dtype=np.float64).reshape(4)
            self._log_k_fixed = np.clip(np.log(fixed), self._log_k_lo, self._log_k_hi)

    @property
    def action_dim(self) -> int:
        return self.cfg.action_dim

    @property
    def tip_ref_T(self) -> np.ndarray:
        """Current nominal Task-Frame tip reference position ``(3,)`` [m]."""
        return self._tip_ref_T.copy()

    @property
    def q_tip_ref_W(self) -> np.ndarray:
        """Current world-frame peg tip reference quaternion ``(w, x, y, z)``."""
        return self._q_tip_ref_W.copy()

    @property
    def eff_stiffness_4d(self) -> np.ndarray:
        """Nominal filtered 4D stiffness ``[k_uv, k_n, k_tilt, k_yaw]`` (without DR scale)."""
        return np.exp(self._log_k_eff)

    @property
    def eff_stiffness_6d(self) -> np.ndarray:
        """Actual commanded 6D stiffness ``[k_uv, k_uv, k_n, k_tilt, k_tilt, k_yaw]``."""
        k4 = np.exp(self._log_k_eff) * self._stiffness_scale
        return np.array([k4[0], k4[0], k4[1], k4[2], k4[2], k4[3]], dtype=np.float64)

    @property
    def eff_log_k_norm(self) -> np.ndarray:
        """Normalized nominal filtered log stiffness ratio ``log(K_eff/K_base)/beta`` in ``[-1, 1]``."""
        return np.clip((self._log_k_eff - self._log_k_base) / self._beta, -1.0, 1.0)

    @property
    def prev_action_padded(self) -> np.ndarray:
        """Clipped previous action zero-padded to ``(10,)``."""
        return self._prev_action.copy()

    @property
    def k_base_4d(self) -> np.ndarray:
        """Geometric-mean baseline stiffness ``[k_uv, k_n, k_tilt, k_yaw]``."""
        return np.exp(self._log_k_base)

    def _box_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array(
            [
                -self.cfg.box_uv,
                -self.cfg.box_uv,
                -(self._hole_depth + self.cfg.box_w_bottom_margin),
            ],
            dtype=np.float64,
        )
        hi = np.array([self.cfg.box_uv, self.cfg.box_uv, self.cfg.box_w_top], dtype=np.float64)
        return lo, hi

    def _update_ref_quat(self) -> np.ndarray:
        q_swing = rotvec_to_quat(
            np.array([self._theta_u, self._theta_v, 0.0], dtype=np.float64)
        )
        q_twist = rotvec_to_quat(np.array([0.0, 0.0, self._theta_n], dtype=np.float64))
        self._q_tip_ref_W = quat_normalize(quat_mul(quat_mul(self._tf.quat, q_swing), q_twist))
        return self._tf.compose_swing_twist_tcp_quat(
            self._theta_u, self._theta_v, self._theta_n
        )

    def set_stiffness_scale(self, scale: float | np.ndarray) -> None:
        """Apply hidden physical stiffness mismatch multiplier (never exposed to Actor)."""
        arr = np.asarray(scale, dtype=np.float64)
        if arr.ndim == 0:
            self._stiffness_scale = np.full(4, float(arr), dtype=np.float64)
        else:
            s = arr.reshape(4)
            self._stiffness_scale = s.copy()

    def reset(
        self,
        tf: TaskFrame,
        tip_pos_T: np.ndarray,
        tip_quat_W: np.ndarray,
        *,
        exposed_length: float | None = None,
        hole_depth: float | None = None,
        stiffness_scale: float | np.ndarray = 1.0,
    ) -> None:
        """Initialize reference pose, Swing x Twist state, and filtered stiffness at episode start."""
        self._tf = tf
        if exposed_length is not None:
            self._exposed_length = float(exposed_length)
        if hole_depth is not None:
            self._hole_depth = float(hole_depth)

        lo, hi = self._box_bounds()
        self._tip_ref_T = np.clip(np.asarray(tip_pos_T, dtype=np.float64).reshape(3), lo, hi)

        q_rel = quat_mul(quat_inv(self._tf.quat), quat_normalize(tip_quat_W))
        q_twist = swing_twist_axis(q_rel, _Z_UNIT)
        q_swing = quat_mul(q_rel, quat_inv(q_twist))
        swing_rv = quat_to_rotvec(q_swing)
        twist_rv = quat_to_rotvec(q_twist)

        self._theta_u = float(np.clip(swing_rv[0], -self.cfg.max_tilt, self.cfg.max_tilt))
        self._theta_v = float(np.clip(swing_rv[1], -self.cfg.max_tilt, self.cfg.max_tilt))
        self._theta_n = float(np.clip(twist_rv[2], -self.cfg.max_yaw, self.cfg.max_yaw))
        self._update_ref_quat()

        self._log_k_eff = (
            self._log_k_fixed.copy()
            if self.cfg.action_mode == "pose6d"
            else self._log_k_base.copy()
        )
        self.set_stiffness_scale(stiffness_scale)
        self._prev_action = np.zeros(10, dtype=np.float64)
        self._spiral_latched_uv = None
        self._spiral_in_hole = False
        self._spiral_hole_count = 0
        self._spiral_theta = 0.0
        self._spiral_dir = 1.0
        self._spiral_interleave = False
        self._spiral_offset_curr = 0.0
        self._spiral_res_uv = np.zeros(2, dtype=np.float64)

    def _spiral_rim_target_uv(
        self,
        p_tip: np.ndarray,
        d_rel: float,
        *,
        is_contacted: bool,
        step_dt: float,
    ) -> tuple[np.ndarray | None, np.ndarray, bool]:
        """Compute anchored, strictly no-vision SE(3)-invariant spiral rim target.

        Returns ``(anchored_base_uv, hole_relax_delta_uv, on_rim_glide)``:
        - When ``on_rim_glide=True``, ``anchored_base_uv = _spiral_latched_uv + spiral_uv``
          so the search spiral stays strictly centered over the contact-latch point.
        - When ``_spiral_in_hole=True``, returns ``(None, hole_relax_delta_uv, False)``
          so RL regains full incremental lateral authority inside the bore.
        """
        if self.cfg.base_mode != "spiral_compliant" or not is_contacted:
            return None, np.zeros(2, dtype=np.float64), False

        d = max(0.0, float(d_rel))
        if self._spiral_in_hole:
            if d < self.cfg.spiral_hole_exit_depth:
                self._spiral_in_hole = False
                self._spiral_hole_count = 0
                if self._spiral_latched_uv is not None:
                    b_cur = max(self.cfg.spiral_pitch / (2.0 * math.pi), 1e-6)
                    r_cur = min(
                        self.cfg.spiral_max_radius,
                        b_cur * self._spiral_theta + self._spiral_offset_curr,
                    )
                    sp_cur = np.array(
                        [r_cur * math.cos(self._spiral_theta), r_cur * math.sin(self._spiral_theta)],
                        dtype=np.float64,
                    )
                    lim = float(self.cfg.spiral_max_res_drift)
                    self._spiral_res_uv = np.clip(
                        self._tip_ref_T[:2] - (self._spiral_latched_uv + sp_cur), -lim, lim
                    )
            else:
                relax = -float(self.cfg.spiral_hole_center_gain) * (
                    self._tip_ref_T[:2] - p_tip[:2]
                )
                return None, relax, False
        elif d >= self.cfg.spiral_hole_enter_depth:
            self._spiral_hole_count += 1
            if self._spiral_hole_count >= max(1, int(self.cfg.spiral_hole_debounce_steps)):
                self._spiral_in_hole = True
                relax = -float(self.cfg.spiral_hole_center_gain) * (
                    self._tip_ref_T[:2] - p_tip[:2]
                )
                return None, relax, False
        else:
            self._spiral_hole_count = 0

        if self._spiral_latched_uv is None:
            self._spiral_latched_uv = p_tip[:2].copy()
            self._spiral_theta = 0.0
            self._spiral_dir = 1.0
            self._spiral_interleave = False
            self._spiral_offset_curr = 0.0
            self._spiral_res_uv = np.zeros(2, dtype=np.float64)

        b = max(self.cfg.spiral_pitch / (2.0 * math.pi), 1e-6)
        theta_max = self.cfg.spiral_max_radius / b
        lag_uv = math.hypot(
            float(self._tip_ref_T[0] - p_tip[0]),
            float(self._tip_ref_T[1] - p_tip[1]),
        )
        lag_span = max(self.cfg.spiral_lag_full - self.cfg.spiral_lag_start, 1e-6)
        speed_scale = float(
            np.clip(1.0 - max(0.0, lag_uv - self.cfg.spiral_lag_start) / lag_span, 0.0, 1.0)
        )
        r_curr = min(self.cfg.spiral_max_radius, b * self._spiral_theta + self._spiral_offset_curr)
        ds = math.hypot(r_curr, b)
        max_step = self.cfg.spiral_speed * speed_scale * step_dt
        dtheta = min(max_step / max(ds, 1e-6), float(self.cfg.spiral_max_dtheta) * speed_scale)
        theta_next = self._spiral_theta + self._spiral_dir * dtheta
        if theta_next >= theta_max:
            theta_next = theta_max
            self._spiral_dir = -1.0
            self._spiral_interleave = not self._spiral_interleave
        elif theta_next <= 0.0:
            theta_next = 0.0
            self._spiral_dir = 1.0
            self._spiral_interleave = not self._spiral_interleave
        self._spiral_theta = theta_next

        # Smoothly slew interleave offset (zero turnaround step discontinuity).
        target_offset = 0.5 * self.cfg.spiral_pitch if self._spiral_interleave else 0.0
        max_off_step = 0.5 * max(max_step, 1e-6)
        off_err = target_offset - self._spiral_offset_curr
        self._spiral_offset_curr += float(np.clip(off_err, -max_off_step, max_off_step))

        r_next = min(self.cfg.spiral_max_radius, b * theta_next + self._spiral_offset_curr)
        spiral_uv = np.array(
            [r_next * math.cos(theta_next), r_next * math.sin(theta_next)],
            dtype=np.float64,
        )
        return self._spiral_latched_uv + spiral_uv, np.zeros(2, dtype=np.float64), True

    def base_axial_velocity(
        self,
        d_rel: float,
        *,
        tip_w: float | None = None,
        is_contacted: bool = False,
        expected_axial_uncertainty: float = 0.0,
    ) -> float:
        """Return smooth ``CompliantAxialBase`` descent speed [m/s].

        Uses fast free-air approach (``base_vel_approach = 8 mm/s``) while safely
        above ``expected_axial_uncertainty + approach_slow_margin`` prior to
        contact (matching ``ForceDockingBase``), then decelerates smoothly to
        ``1.5 mm/s`` for soft rim touchdown (< 10 N).
        """
        if self.cfg.base_mode == "zero":
            return 0.0
        d = max(0.0, float(d_rel))
        slow_margin = (
            self.cfg.spiral_approach_slow_margin
            if self.cfg.base_mode == "spiral_compliant"
            else self.cfg.approach_slow_margin
        )
        v_touch = (
            self.cfg.spiral_base_vel_touch
            if self.cfg.base_mode == "spiral_compliant"
            else self.cfg.base_vel_touch
        )
        if (
            not is_contacted
            and d < 1e-6
            and tip_w is not None
            and float(tip_w) > float(expected_axial_uncertainty) + slow_margin
        ):
            return float(self.cfg.base_vel_approach)
        if d < self.cfg.touch_to_cruise_depth:
            return float(v_touch)
        if d < self.cfg.cruise_to_final_ratio * self._hole_depth:
            return float(self.cfg.base_vel_cruise)
        return float(self.cfg.base_vel_final)

    def spring_deflection_task(
        self,
        tip_pos_T: np.ndarray,
        tip_quat_W: np.ndarray,
    ) -> np.ndarray:
        """Return 6D spring deflection ``[p_tip_ref^T - p_tip^T; log(R_tip^T R_tip_ref)^v]``."""
        dp_T = self._tip_ref_T - np.asarray(tip_pos_T, dtype=np.float64).reshape(3)
        q_tip = quat_normalize(tip_quat_W)
        dr_tip = quat_to_rotvec(quat_mul(quat_inv(q_tip), self._q_tip_ref_W))
        return np.concatenate([dp_T, dr_tip])

    def apply(
        self,
        action: np.ndarray,
        tip_pos_T: np.ndarray,
        d_rel: float,
        *,
        dt: float | None = None,
        is_contacted: bool = False,
        expected_axial_uncertainty: float = 0.0,
    ) -> tuple[ActionCommand, np.ndarray]:
        """Integrate one normalized RL action and return ``(ActionCommand, clipped_padded_10d)``."""
        a_in = np.asarray(action, dtype=np.float64).reshape(-1)
        if a_in.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action shape ({self.action_dim},) for action_mode={self.cfg.action_mode!r}, "
                f"got {a_in.shape}."
            )
        a_clip = np.clip(a_in, -1.0, 1.0)
        a_pad = np.zeros(10, dtype=np.float64)
        a_pad[: self.action_dim] = a_clip
        self._prev_action = a_pad.copy()

        p_tip = np.asarray(tip_pos_T, dtype=np.float64).reshape(3)
        step_dt = float(self.cfg.dt if dt is None else dt)
        v_base = self.base_axial_velocity(
            d_rel,
            tip_w=float(p_tip[2]),
            is_contacted=is_contacted,
            expected_axial_uncertainty=expected_axial_uncertainty,
        )
        anchored_uv, hole_relax_uv, on_rim_glide = self._spiral_rim_target_uv(
            p_tip,
            d_rel,
            is_contacted=is_contacted,
            step_dt=step_dt,
        )
        # Symmetric proprioceptive touchdown guard: before clearing 2 mm entry depth,
        # bound axial residual symmetrically so rigid solref=0.005 impacts stay < ~14 N
        # with ZERO Jensen drift under Gaussian exploration (E[dw_res] == 0).
        if (
            self.cfg.touch_down_delta_w is not None
            and max(0.0, float(d_rel)) < self.cfg.touch_to_cruise_depth
        ):
            dw_res = self.cfg.touch_down_delta_w * a_pad[2]
        else:
            dw_res = self.cfg.delta_w * a_pad[2]
        w_base_next = self._tip_ref_T[2] - v_base * step_dt
        if on_rim_glide and anchored_uv is not None:
            # Soft rim axial preload cuts mu*Fn friction stall and suppresses 500 Hz chatter
            # while anchoring the spiral center around _spiral_latched_uv (zero drift!).
            w_base_next = max(w_base_next, float(p_tip[2]) - float(self.cfg.spiral_rim_preload))
            res_step = self.cfg.delta_uv * float(self.cfg.spiral_rim_uv_scale) * a_pad[:2]
            lim = float(self.cfg.spiral_max_res_drift)
            self._spiral_res_uv = np.clip(self._spiral_res_uv + res_step, -lim, lim)
            uv_cand = anchored_uv + self._spiral_res_uv
        else:
            uv_cand = self._tip_ref_T[:2] + hole_relax_uv + self.cfg.delta_uv * a_pad[:2]
        p_cand = np.array([uv_cand[0], uv_cand[1], w_base_next + dw_res], dtype=np.float64)
        leash = np.array(
            [self.cfg.leash_uv, self.cfg.leash_uv, self.cfg.leash_w],
            dtype=np.float64,
        )
        p_leashed = p_tip + np.clip(p_cand - p_tip, -leash, leash)
        lo, hi = self._box_bounds()
        self._tip_ref_T = np.clip(p_leashed, lo, hi)

        self._theta_u = float(
            np.clip(self._theta_u + self.cfg.delta_tilt * a_pad[3], -self.cfg.max_tilt, self.cfg.max_tilt)
        )
        self._theta_v = float(
            np.clip(self._theta_v + self.cfg.delta_tilt * a_pad[4], -self.cfg.max_tilt, self.cfg.max_tilt)
        )
        self._theta_n = float(
            np.clip(self._theta_n + self.cfg.delta_yaw * a_pad[5], -self.cfg.max_yaw, self.cfg.max_yaw)
        )
        q_tcp_cmd = self._update_ref_quat()
        p_tcp_cmd = self._tf.tip_pivot_tcp_pos(
            self._tip_ref_T, q_tcp_cmd, self._exposed_length
        )

        # Passive VICES: first-order log-stiffness LPF prevents instantaneous energy injection.
        if self.cfg.action_mode == "vices10d":
            target_log_k = self._log_k_base + self._beta * a_pad[6:10]
            alpha_k = float(self.cfg.stiffness_lpf_alpha)
            self._log_k_eff = (1.0 - alpha_k) * self._log_k_eff + alpha_k * target_log_k
            self._log_k_eff = np.clip(self._log_k_eff, self._log_k_lo, self._log_k_hi)
        else:
            self._log_k_eff = self._log_k_fixed.copy()

        cmd = ActionCommand(
            mode="pose",
            pos=p_tcp_cmd,
            quat=q_tcp_cmd,
            stiffness=self.eff_stiffness_6d,
            task_quat=self._tf.quat,
            compliance_offset_local=np.array(
                [0.0, 0.0, self._exposed_length], dtype=np.float64
            ),
        )
        return cmd, a_pad
