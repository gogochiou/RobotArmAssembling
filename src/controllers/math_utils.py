"""SO(3) quaternion and MuJoCo site kinematics helpers.

All quaternions follow MuJoCo's ``(w, x, y, z)`` scalar-first convention.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_inv(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n2 = float(np.dot(q, q))
    if n2 < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quat_conj(q) / n2


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    v = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-8:
        return quat_normalize(np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]))
    half = 0.5 * angle
    s = math.sin(half) / angle
    return np.array([math.cos(half), v[0] * s, v[1] * s, v[2] * s], dtype=np.float64)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Shortest-path rotation vector (axis * angle in [-pi, pi]) from unit quaternion."""
    q = quat_normalize(q)
    if q[0] < 0.0:
        q = -q
    vec = q[1:]
    sin_half = float(np.linalg.norm(vec))
    if sin_half < 1e-8:
        return 2.0 * vec
    angle = 2.0 * math.atan2(sin_half, float(q[0]))
    return (angle / sin_half) * vec


def quat_error_rotvec(q_target: np.ndarray, q_current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector rotating ``q_current`` onto ``q_target``."""
    q_err = quat_mul(quat_normalize(q_target), quat_inv(quat_normalize(q_current)))
    return quat_to_rotvec(q_err)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path spherical linear interpolation between unit quaternions."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.999995:
        return quat_normalize((1.0 - alpha) * q0 + alpha * q1)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_theta
    w1 = math.sin(alpha * theta) / sin_theta
    return quat_normalize(w0 * q0 + w1 * q1)


def twist_z(q: np.ndarray) -> np.ndarray:
    """Extract pure rotation about world z from quaternion ``q`` (swing-twist)."""
    t = np.array([q[0], 0.0, 0.0, q[3]], dtype=np.float64)
    return quat_normalize(t)


def swing_twist_axis(q: np.ndarray, axis_unit: np.ndarray) -> np.ndarray:
    """Extract the pure twist quaternion about an arbitrary unit vector ``axis_unit``.

    Handles the 180-deg swing degeneracy (where ``w ≈ 0`` and the vector part is
    orthogonal to ``axis_unit``) by returning the identity quaternion.
    """
    qn = quat_normalize(q)
    a = np.asarray(axis_unit, dtype=np.float64).reshape(3)
    a_norm = float(np.linalg.norm(a))
    if a_norm < 1e-12:
        raise ValueError(f"axis_unit must be non-zero, got {axis_unit}.")
    a = a / a_norm
    proj = float(np.dot(qn[1:], a)) * a
    twist = np.array([qn[0], proj[0], proj[1], proj[2]], dtype=np.float64)
    if float(np.linalg.norm(twist)) < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quat_normalize(twist)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(w, x, y, z)`` to a ``(3, 3)`` rotation matrix."""
    qn = quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a ``(3, 3)`` rotation matrix to MuJoCo ``(w, x, y, z)`` unit quaternion."""
    mat = np.asarray(R, dtype=np.float64).reshape(9)
    q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, mat)
    return quat_normalize(q)


def skew(v: np.ndarray) -> np.ndarray:
    """Return the ``(3, 3)`` skew-symmetric cross-product matrix ``[v]_x``."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``v`` by unit quaternion ``q = (w, x, y, z)``."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    # t = 2 * cross(q_vec, v); v' = v + w * t + cross(q_vec, t)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        [
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ],
        dtype=np.float64,
    )


def quat_rotate_z(q: np.ndarray, length: float) -> np.ndarray:
    """Rotate ``[0, 0, length]`` by unit quaternion ``q = (w, x, y, z)``."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(length) * np.array(
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=np.float64,
    )


def clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if max_norm <= 0.0:
        return np.zeros_like(v)
    n = float(np.linalg.norm(v))
    if n <= max_norm or n < 1e-12:
        return v.copy()
    return v * (max_norm / n)


def get_site_pose(
    model: mujoco.MjModel, data: mujoco.MjData, site_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos (3,), quat (4,))`` of a site in world coordinates."""
    pos = data.site_xpos[site_id].copy()
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site_id])
    return pos, quat


def get_site_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    dof_ids: np.ndarray,
) -> np.ndarray:
    """Return the ``(6, n_arm)`` geometric Jacobian ``[J_pos; J_rot]`` at ``site_id``."""
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return np.vstack([jacp[:, dof_ids], jacr[:, dof_ids]])


def get_arm_indices(
    model: mujoco.MjModel, joint_names: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(qpos_ids, dof_ids, q_min, q_max)`` for the arm joints."""
    qpos_ids = []
    dof_ids = []
    q_min = []
    q_max = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint {name!r} not found in MuJoCo model.")
        qpos_ids.append(int(model.jnt_qposadr[jid]))
        dof_ids.append(int(model.jnt_dofadr[jid]))
        q_min.append(float(model.jnt_range[jid, 0]))
        q_max.append(float(model.jnt_range[jid, 1]))
    return (
        np.array(qpos_ids, dtype=np.int64),
        np.array(dof_ids, dtype=np.int64),
        np.array(q_min, dtype=np.float64),
        np.array(q_max, dtype=np.float64),
    )
