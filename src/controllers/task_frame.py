"""Stateless SE(3) Task-Frame geometry helpers shared by policies, eval, and RL.

Coordinate conventions (matching ``docs/phase5_plan.html`` Section 1):
- Task Frame ``F_T = (R_T, p_T)`` is anchored at the nominal hole ``mouth`` site,
  with ``+z_T`` pointing straight OUT of the hole (insertion direction is ``-z_T``).
- ``peg_body`` is rotated by ``R_y(pi) = diag(-1, 1, -1)`` relative to flange/TCP,
  so the aligned TCP orientation is ``R_tcp* = R_T R_y(pi)`` (``q_tcp* = q_T * q_y(pi)``)
  and ``+z_tip = -z_tcp``.
"""

from __future__ import annotations

import numpy as np

from controllers.math_utils import (
    quat_mul,
    quat_normalize,
    quat_rotate_z,
    quat_to_mat,
    rotvec_to_quat,
)

_Q_Y_PI = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
_R_Y_PI = np.diag([-1.0, 1.0, -1.0])


class TaskFrame:
    """Immutable SE(3) Task Frame defined by a nominal hole mouth pose."""

    def __init__(
        self,
        pos: np.ndarray | tuple[float, float, float],
        quat: np.ndarray | tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        self._pos = np.asarray(pos, dtype=np.float64).reshape(3).copy()
        self._quat = quat_normalize(np.asarray(quat, dtype=np.float64).reshape(4))
        self._R = quat_to_mat(self._quat)
        self._target_tcp_quat = quat_normalize(quat_mul(self._quat, _Q_Y_PI))
        self._target_tcp_R = self._R @ _R_Y_PI

    @property
    def pos(self) -> np.ndarray:
        """Nominal hole mouth origin ``p_T`` in world frame ``(3,)`` [m]."""
        return self._pos.copy()

    @property
    def quat(self) -> np.ndarray:
        """Nominal hole mouth orientation ``q_T`` ``(w, x, y, z)`` in world frame."""
        return self._quat.copy()

    @property
    def R(self) -> np.ndarray:
        """Nominal Task-Frame rotation matrix ``R_T`` ``(3, 3)`` mapping ``F_T -> F_W``."""
        return self._R.copy()

    @property
    def x_axis(self) -> np.ndarray:
        """Tangent axis ``+x_T`` (``u``) in world frame ``(3,)``."""
        return self._R[:, 0].copy()

    @property
    def y_axis(self) -> np.ndarray:
        """Tangent axis ``+y_T`` (``v``) in world frame ``(3,)``."""
        return self._R[:, 1].copy()

    @property
    def z_axis(self) -> np.ndarray:
        """Outward hole normal ``+z_T`` (``w``) in world frame ``(3,)``."""
        return self._R[:, 2].copy()

    @property
    def target_tcp_quat(self) -> np.ndarray:
        """Aligned TCP orientation ``q_tcp* = q_T * q_y(pi)`` ``(w, x, y, z)``."""
        return self._target_tcp_quat.copy()

    @property
    def target_tcp_R(self) -> np.ndarray:
        """Aligned TCP rotation matrix ``R_tcp* = R_T R_y(pi)`` ``(3, 3)``."""
        return self._target_tcp_R.copy()

    def world_to_task_pos(self, p_W: np.ndarray) -> np.ndarray:
        """Transform a 3D position from world frame ``F_W`` into task frame ``F_T``."""
        return self._R.T @ (np.asarray(p_W, dtype=np.float64).reshape(3) - self._pos)

    def task_to_world_pos(self, p_T: np.ndarray) -> np.ndarray:
        """Transform a 3D position from task frame ``F_T`` into world frame ``F_W``."""
        return self._pos + self._R @ np.asarray(p_T, dtype=np.float64).reshape(3)

    def world_to_task_vec(self, v_W: np.ndarray) -> np.ndarray:
        """Rotate a free 3D vector from world frame ``F_W`` into task frame ``F_T``."""
        return self._R.T @ np.asarray(v_W, dtype=np.float64).reshape(3)

    def task_to_world_vec(self, v_T: np.ndarray) -> np.ndarray:
        """Rotate a free 3D vector from task frame ``F_T`` into world frame ``F_W``."""
        return self._R @ np.asarray(v_T, dtype=np.float64).reshape(3)

    def hover_tcp_pos(self, exposed_length: float, hover_clearance: float) -> np.ndarray:
        """World-frame TCP position hovering ``hover_clearance`` [m] along ``+z_T``."""
        return self._pos + (float(exposed_length) + float(hover_clearance)) * self._R[:, 2]

    @staticmethod
    def tip_pos_world(
        tcp_pos_W: np.ndarray,
        tcp_quat_W: np.ndarray,
        exposed_length: float,
    ) -> np.ndarray:
        """Compute world-frame peg tip position from TCP pose and exposed peg length."""
        p_tcp = np.asarray(tcp_pos_W, dtype=np.float64).reshape(3)
        return p_tcp + quat_rotate_z(quat_normalize(tcp_quat_W), float(exposed_length))

    def tip_pivot_tcp_pos(
        self,
        tip_pos_T: np.ndarray,
        tcp_quat_W: np.ndarray,
        exposed_length: float,
    ) -> np.ndarray:
        """Exact TCP world position placing the peg tip at ``tip_pos_T`` for ``tcp_quat_W``."""
        p_tip_W = self.task_to_world_pos(tip_pos_T)
        return p_tip_W - quat_rotate_z(quat_normalize(tcp_quat_W), float(exposed_length))

    def compose_swing_twist_tcp_quat(
        self,
        theta_u: float,
        theta_v: float,
        theta_n: float,
    ) -> np.ndarray:
        """Compose Swing x Twist tip orientation and return the corresponding TCP quaternion.

        ``R_tip = R_T exp([theta_u, theta_v, 0]_x) R_z(theta_n), R_tcp = R_tip R_y(pi)``.
        """
        q_swing = rotvec_to_quat(np.array([float(theta_u), float(theta_v), 0.0], dtype=np.float64))
        q_twist = rotvec_to_quat(np.array([0.0, 0.0, float(theta_n)], dtype=np.float64))
        q_tip = quat_mul(quat_mul(self._quat, q_swing), q_twist)
        return quat_normalize(quat_mul(q_tip, _Q_Y_PI))

    @staticmethod
    def wrench_world_tcp_to_tip_world(
        w_tcp_W: np.ndarray,
        tcp_quat_W: np.ndarray,
        exposed_length: float,
    ) -> np.ndarray:
        """Transport a world-frame external wrench instantaneously from TCP to peg tip."""
        w = np.asarray(w_tcp_W, dtype=np.float64).reshape(6)
        f_W = w[:3]
        tau_tcp_W = w[3:]
        r_W = quat_rotate_z(quat_normalize(tcp_quat_W), float(exposed_length))
        tau_tip_W = tau_tcp_W - np.cross(r_W, f_W)
        return np.concatenate([f_W.copy(), tau_tip_W])

    def wrench_world_tcp_to_tip_task(
        self,
        w_tcp_W: np.ndarray,
        tcp_quat_W: np.ndarray,
        exposed_length: float,
    ) -> np.ndarray:
        """Transport a world-frame TCP wrench to peg tip and rotate into task frame ``F_T``."""
        w_tip_W = self.wrench_world_tcp_to_tip_world(w_tcp_W, tcp_quat_W, exposed_length)
        return np.concatenate([self._R.T @ w_tip_W[:3], self._R.T @ w_tip_W[3:]])

    @staticmethod
    def peg_axial_torque(w_tip_W: np.ndarray, tcp_quat_W: np.ndarray) -> float:
        """Torque component along the peg's own ``+z_tip = -z_tcp`` axis."""
        tau_tip_W = np.asarray(w_tip_W, dtype=np.float64).reshape(6)[3:]
        z_tip = -quat_rotate_z(quat_normalize(tcp_quat_W), 1.0)
        return float(np.dot(z_tip, tau_tip_W))
