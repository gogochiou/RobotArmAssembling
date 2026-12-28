"""Stationary, anti-hacking, discounted potential-shaped FORGE reward (Rev 1.2).

Implements Section 4.3 exactly:
- Potential shaping: ``r_prog(t) = w_delta * (gamma * Phi(s_t) - Phi(s_{t-1}))``
  so any closed-loop oscillation cycle has discounted sum <= 0.
- Smooth lateral gate ``exp(-(e_xy / sigma_gate)^2)`` on insertion depth.
- Folded rectangular yaw kernel inside both ``Phi(s)`` and ``r_dense``.
- FORGE 500 Hz peak contact force quadratic penalty above ``F_limit``.
- Stationary time cost ``-c_time`` and ``R_succ = 250.0`` preventing 94% hover hacking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RewardConfig:
    """Balanced default reward weights from Phase 6 Rev 1.2 Section 4.3."""

    w_delta: float = 30.0
    sigma_kp: float = 0.015  # [m]
    gamma: float = 0.99

    w_xy: float = 0.35
    sigma_xy: float = 0.003  # [m]
    w_depth: float = 0.65
    sigma_gate_min: float = 0.0015  # [m]

    w_tilt: float = 0.25
    sigma_tilt: float = math.radians(3.0)
    w_yaw: float = 0.25
    sigma_yaw: float = math.radians(8.0)

    w_peak: float = 3.0
    w_rms: float = 0.08

    c_time: float = 0.06
    w_da: float = 0.05
    w_a: float = 0.005
    w_coll: float = 5.0
    r_succ: float = 250.0


class AssemblyRewardCalculator:
    """Computes stationary FORGE-conditioned assembly rewards and breakdown terms."""

    def __init__(self, cfg: RewardConfig | None = None) -> None:
        self.cfg = cfg or RewardConfig()
        self._prev_phi: float = 0.0
        self._prev_illegal_count: int = 0
        self._prev_action: np.ndarray = np.zeros(10, dtype=np.float64)

    @property
    def prev_phi(self) -> float:
        return self._prev_phi

    def _compute_keypoint_error(
        self,
        tip_in_mouth: np.ndarray,
        tilt_error_rad: float,
        hole_depth: float,
    ) -> float:
        """Mean Euclidean error of two axial keypoints (tip and top of seated segment)."""
        p_tip = np.asarray(tip_in_mouth, dtype=np.float64).reshape(3)
        h = float(hole_depth)
        p_tip_target = np.array([0.0, 0.0, -h], dtype=np.float64)
        e_tip = float(np.linalg.norm(p_tip - p_tip_target))
        s = math.sin(float(tilt_error_rad))
        c = math.cos(float(tilt_error_rad))
        p_top = p_tip + np.array([h * s, 0.0, h * c], dtype=np.float64)
        e_top = float(np.linalg.norm(p_top))
        return 0.5 * (e_tip + e_top)

    def compute_potential(
        self,
        info: dict[str, Any],
        *,
        hole_depth: float,
        symmetry: int,
        peg_z_in_mouth: np.ndarray | None = None,
    ) -> float:
        """Compute bounded potential ``Phi(s)`` using axial keypoints + folded yaw kernel."""
        tip_in_mouth = np.asarray(info["tip_in_mouth"], dtype=np.float64).reshape(3)
        h = float(hole_depth)
        p_tip_target = np.array([0.0, 0.0, -h], dtype=np.float64)
        e_tip = float(np.linalg.norm(tip_in_mouth - p_tip_target))

        if peg_z_in_mouth is not None:
            z_vec = np.asarray(peg_z_in_mouth, dtype=np.float64).reshape(3)
            p_top = tip_in_mouth + h * z_vec
            e_top = float(np.linalg.norm(p_top))
            e_kp = 0.5 * (e_tip + e_top)
        else:
            tilt_rad = float(info.get("tilt_error_rad", 0.0))
            e_kp = self._compute_keypoint_error(tip_in_mouth, tilt_rad, h)

        phi = 1.0 / (1.0 + (e_kp / self.cfg.sigma_kp) ** 2)
        if int(symmetry) > 0:
            yaw_err = float(info.get("yaw_error_rad", 0.0))
            phi += 0.5 / (1.0 + (yaw_err / self.cfg.sigma_yaw) ** 2)
        return float(phi)

    def reset(
        self,
        info: dict[str, Any],
        *,
        hole_depth: float,
        symmetry: int,
        peg_z_in_mouth: np.ndarray | None = None,
    ) -> None:
        """Reset potential baseline and illegal collision counter at episode start."""
        self._prev_phi = self.compute_potential(
            info,
            hole_depth=hole_depth,
            symmetry=symmetry,
            peg_z_in_mouth=peg_z_in_mouth,
        )
        self._prev_illegal_count = int(info.get("illegal_collision_count", 0))
        self._prev_action = np.zeros(10, dtype=np.float64)

    def compute(
        self,
        info: dict[str, Any],
        action: np.ndarray,
        *,
        hole_depth: float,
        symmetry: int,
        clearance: float,
        chamfer_sum: float,
        force_limit_n: float,
        is_success: bool,
        peg_z_in_mouth: np.ndarray | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute total step reward and component breakdown dictionary."""
        cfg = self.cfg
        a_t = np.zeros(10, dtype=np.float64)
        a_in = np.asarray(action, dtype=np.float64).reshape(-1)
        n = min(a_in.size, 10)
        a_t[:n] = np.clip(a_in[:n], -1.0, 1.0)

        phi = self.compute_potential(
            info,
            hole_depth=hole_depth,
            symmetry=symmetry,
            peg_z_in_mouth=peg_z_in_mouth,
        )
        r_prog = cfg.w_delta * (cfg.gamma * phi - self._prev_phi)

        e_xy = float(info.get("lateral_error", 0.0))
        d_true = float(info.get("insertion_depth", 0.0))
        tilt_rad = float(info.get("tilt_error_rad", 0.0))
        yaw_rad = float(info.get("yaw_error_rad", 0.0))
        sigma_gate = max(float(clearance) + float(chamfer_sum), cfg.sigma_gate_min)

        r_xy = cfg.w_xy / (1.0 + (e_xy / cfg.sigma_xy) ** 2)
        depth_ratio = min(max(d_true, 0.0) / max(float(hole_depth), 1e-6), 1.0)
        r_depth = cfg.w_depth * math.exp(-((e_xy / sigma_gate) ** 2)) * depth_ratio
        r_tilt = cfg.w_tilt / (1.0 + (tilt_rad / cfg.sigma_tilt) ** 2)
        r_yaw = (
            cfg.w_yaw / (1.0 + (yaw_rad / cfg.sigma_yaw) ** 2)
            if int(symmetry) > 0
            else 0.0
        )

        f_lim = max(float(force_limit_n), 1e-6)
        f_peak = float(info.get("step_peak_contact_force", 0.0))
        f_rms = float(info.get("contact_force_norm", 0.0))
        excess = max(0.0, (f_peak - f_lim) / f_lim)
        r_force_peak = -cfg.w_peak * (excess * excess)
        r_force_rms = -cfg.w_rms * (f_rms / f_lim)

        r_time = -cfg.c_time
        r_da = -cfg.w_da * float(np.sum((a_t - self._prev_action) ** 2))
        r_a = -cfg.w_a * float(np.sum(a_t * a_t))

        illegal_total = int(info.get("illegal_collision_count", 0))
        delta_illegal = max(0, illegal_total - self._prev_illegal_count)
        r_coll = -cfg.w_coll if delta_illegal > 0 else 0.0

        r_succ = cfg.r_succ if is_success else 0.0

        r_total = (
            r_prog
            + r_xy
            + r_depth
            + r_tilt
            + r_yaw
            + r_force_peak
            + r_force_rms
            + r_time
            + r_da
            + r_a
            + r_coll
            + r_succ
        )

        self._prev_phi = phi
        self._prev_illegal_count = illegal_total
        self._prev_action = a_t.copy()

        terms = {
            "prog": float(r_prog),
            "xy": float(r_xy),
            "depth": float(r_depth),
            "tilt": float(r_tilt),
            "yaw": float(r_yaw),
            "force_peak": float(r_force_peak),
            "force_rms": float(r_force_rms),
            "time": float(r_time),
            "action_rate": float(r_da),
            "action_mag": float(r_a),
            "collision": float(r_coll),
            "success": float(r_succ),
            "total": float(r_total),
            "phi": float(phi),
        }
        return float(r_total), terms
