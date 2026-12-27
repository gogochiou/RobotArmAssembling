"""Unified no-vision sensor suite for Franka Panda MuJoCo environments.

Provides consistent proprioception and 6D wrench readings across both
``torque`` and ``position`` actuation modes:
- ``tau_measured`` reads ``data.qfrc_actuator`` (the actual actuator torque in
  both modes, never raw ``data.ctrl``).
- ``wrench_ft`` reads MuJoCo's flange ``<force>`` / ``<torque>`` site sensors,
  converts them from the flange site local frame (parent-on-child internal
  wrench) to the **world-frame external wrench applied BY the environment ON
  the end-effector**, analytically subtracts the gravity wrench of all bodies
  mounted below the wrist sensor, and transports torque to ``tcp_site``.
- ``wrench_jac`` estimates the same world-frame external TCP wrench from
  ``data.qfrc_constraint`` via damped Jacobian-transpose pseudoinverse
  ``(J^T)^+``, making ``wrench_ft`` and ``wrench_jac`` directly comparable.
- Optional first-order low-pass filter, static bias, and Gaussian noise wrapper.

Sign convention (world frame, at ``tcp_site``):
- Pushing the peg downward against the socket produces an upward reaction
  force ``Fz > 0``.
- A lateral contact pushing the peg toward ``+X`` produces ``Fx > 0``.
- Torques follow the right-hand rule ``tau = (p_contact - p_tcp) x F_ext``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from controllers.math_utils import get_arm_indices, get_site_jacobian, get_site_pose
from sim.scene_builder import (
    ARM_JOINT_NAMES,
    TCP_SITE,
    WRIST_FORCE_SENSOR,
    WRIST_TORQUE_SENSOR,
)


@dataclass
class SensorNoiseConfig:
    """Optional realism model for wrench sensing (disabled by default)."""

    lpf_alpha: float = 1.0  # 1.0 = no filtering; (0, 1) = first-order exponential LPF
    force_noise_std: float = 0.0  # [N]
    torque_noise_std: float = 0.0  # [N*m]
    force_bias_range: float = 0.0  # [N] uniform [-r, r] sampled per reset
    torque_bias_range: float = 0.0  # [N*m]
    bias_frame: Literal["world", "sensor"] = "world"
    payload_mass_error_range: float = 0.0  # [kg] uniform [-r, r] mass error (wrench_ft only)
    payload_com_error_range: float = 0.0  # [m] uniform [-r, r]^3 flange-frame CoM error (wrench_ft only)

    def __post_init__(self) -> None:
        if self.bias_frame not in ("world", "sensor"):
            raise ValueError(
                f"bias_frame must be 'world' or 'sensor', got {self.bias_frame!r}."
            )
        if self.payload_mass_error_range < 0.0:
            raise ValueError(
                f"payload_mass_error_range must be non-negative, got {self.payload_mass_error_range}."
            )
        if self.payload_com_error_range < 0.0:
            raise ValueError(
                f"payload_com_error_range must be non-negative, got {self.payload_com_error_range}."
            )


@dataclass
class SensorReading:
    """Raw/filtered no-vision reading collected from ``SensorSuite.read()``.

    Both ``wrench_ft`` and ``wrench_jac`` are expressed in the **world frame**
    at ``tcp_site`` with the **environment-on-robot** sign convention (e.g.,
    ``Fz > 0`` when pushing downward onto a surface).
    """

    q: np.ndarray  # (7,) joint positions [rad]
    dq: np.ndarray  # (7,) joint velocities [rad/s]
    tau_measured: np.ndarray  # (7,) actual joint actuator torques [N*m]
    tcp_pos: np.ndarray  # (3,) TCP position in world frame [m]
    tcp_quat: np.ndarray  # (4,) TCP orientation (w, x, y, z)
    tcp_vel: np.ndarray  # (6,) TCP spatial twist [vx,vy,vz,wx,wy,wz]
    wrench_ft: np.ndarray  # (6,) world-frame external F/T at TCP [Fx,Fy,Fz,Tx,Ty,Tz]
    wrench_jac: np.ndarray  # (6,) Jacobian-estimated world-frame external wrench at TCP


def collect_subtree_bodies(model: mujoco.MjModel, root_body_id: int) -> tuple[int, ...]:
    """Return all body IDs in the kinematic subtree rooted at ``root_body_id`` (inclusive)."""
    subtree = {int(root_body_id)}
    changed = True
    while changed:
        changed = False
        for body_id in range(1, model.nbody):
            if body_id not in subtree and int(model.body_parentid[body_id]) in subtree:
                subtree.add(body_id)
                changed = True
    return tuple(sorted(subtree))


class SensorSuite:
    """Reads proprioception and 6D wrench signals from a MuJoCo ``(model, data)``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: tuple[str, ...] = ARM_JOINT_NAMES,
        tcp_site: str = TCP_SITE,
        force_sensor: str = WRIST_FORCE_SENSOR,
        torque_sensor: str = WRIST_TORQUE_SENSOR,
        noise_cfg: SensorNoiseConfig | None = None,
        compensate_tool_gravity: bool = True,
        wrench_at_tcp: bool = True,
    ) -> None:
        self.noise_cfg = noise_cfg or SensorNoiseConfig()
        self.compensate_tool_gravity = bool(compensate_tool_gravity)
        self.wrench_at_tcp = bool(wrench_at_tcp)

        self._qpos_ids, self._dof_ids, _, _ = get_arm_indices(model, joint_names)

        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site)
        if tcp_id < 0:
            raise ValueError(f"TCP site {tcp_site!r} not found in model.")
        self._tcp_site_id = int(tcp_id)

        f_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor)
        t_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor)
        self._force_adr = int(model.sensor_adr[f_id]) if f_id >= 0 else None
        self._torque_adr = int(model.sensor_adr[t_id]) if t_id >= 0 else None

        sensor_site_id: int | None = None
        if f_id >= 0:
            sensor_site_id = int(model.sensor_objid[f_id])
        elif t_id >= 0:
            sensor_site_id = int(model.sensor_objid[t_id])
        self._ft_site_id = sensor_site_id

        if sensor_site_id is not None:
            tool_root_body = int(model.site_bodyid[sensor_site_id])
            self._tool_body_ids = collect_subtree_bodies(model, tool_root_body)
        else:
            self._tool_body_ids = ()

        self._ft_filtered = np.zeros(6, dtype=np.float64)
        self._jac_filtered = np.zeros(6, dtype=np.float64)
        self._ft_bias = np.zeros(6, dtype=np.float64)
        self._ft_bias_local = np.zeros(6, dtype=np.float64)
        self._jac_bias = np.zeros(6, dtype=np.float64)
        self._payload_mass_error = 0.0
        self._payload_com_error_local = np.zeros(3, dtype=np.float64)
        self._tool_mass_true = float(
            sum(float(model.body_mass[bid]) for bid in self._tool_body_ids)
        )
        self._initialized = False

    @property
    def ft_bias_local(self) -> np.ndarray:
        """Sampled flange-frame static bias ``[b_f^F, b_tau^F]`` (used when ``bias_frame='sensor'``)."""
        return self._ft_bias_local.copy()

    @property
    def ft_bias_world(self) -> np.ndarray:
        """Sampled world-frame static F/T bias (used when ``bias_frame='world'``)."""
        return self._ft_bias.copy()

    @property
    def payload_mass_error(self) -> float:
        """Sampled payload mass error ``dm = m_true - m_est`` [kg] (applied to ``wrench_ft`` only)."""
        return float(self._payload_mass_error)

    @property
    def payload_com_error_local(self) -> np.ndarray:
        """Sampled flange-frame CoM error ``dc^F = c_true^F - c_est^F`` [m] (``wrench_ft`` only)."""
        return self._payload_com_error_local.copy()

    @property
    def tool_mass_true(self) -> float:
        """Total true mass [kg] of all bodies rigidly below the wrist F/T site."""
        return float(self._tool_mass_true)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        self._ft_filtered[:] = 0.0
        self._jac_filtered[:] = 0.0
        self._initialized = False
        cfg = self.noise_cfg
        if rng is not None and (cfg.force_bias_range > 0.0 or cfg.torque_bias_range > 0.0):
            if cfg.bias_frame == "sensor":
                self._ft_bias_local[:3] = rng.uniform(-cfg.force_bias_range, cfg.force_bias_range, size=3)
                self._ft_bias_local[3:] = rng.uniform(-cfg.torque_bias_range, cfg.torque_bias_range, size=3)
                self._ft_bias[:] = 0.0
            else:
                self._ft_bias[:3] = rng.uniform(-cfg.force_bias_range, cfg.force_bias_range, size=3)
                self._ft_bias[3:] = rng.uniform(-cfg.torque_bias_range, cfg.torque_bias_range, size=3)
                self._ft_bias_local[:] = 0.0
            self._jac_bias[:3] = rng.uniform(-cfg.force_bias_range, cfg.force_bias_range, size=3)
            self._jac_bias[3:] = rng.uniform(-cfg.torque_bias_range, cfg.torque_bias_range, size=3)
        else:
            self._ft_bias[:] = 0.0
            self._ft_bias_local[:] = 0.0
            self._jac_bias[:] = 0.0

        if rng is not None and cfg.payload_mass_error_range > 0.0:
            self._payload_mass_error = float(
                rng.uniform(-cfg.payload_mass_error_range, cfg.payload_mass_error_range)
            )
        else:
            self._payload_mass_error = 0.0

        if rng is not None and cfg.payload_com_error_range > 0.0:
            self._payload_com_error_local = rng.uniform(
                -cfg.payload_com_error_range, cfg.payload_com_error_range, size=3
            ).astype(np.float64)
        else:
            self._payload_com_error_local[:] = 0.0

    def _read_world_ft_wrench(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        tcp_pos: np.ndarray,
    ) -> np.ndarray:
        """Read wrist F/T sensor and convert to world-frame external wrench at TCP."""
        if self._ft_site_id is None:
            return np.zeros(6, dtype=np.float64)

        f_local = (
            data.sensordata[self._force_adr : self._force_adr + 3].copy()
            if self._force_adr is not None
            else np.zeros(3, dtype=np.float64)
        )
        t_local = (
            data.sensordata[self._torque_adr : self._torque_adr + 3].copy()
            if self._torque_adr is not None
            else np.zeros(3, dtype=np.float64)
        )

        # Apply flange-frame static bias before rotation and lever-arm transport to TCP.
        if self.noise_cfg.bias_frame == "sensor":
            f_local = f_local + self._ft_bias_local[:3]
            t_local = t_local + self._ft_bias_local[3:]

        # MuJoCo <force>/<torque> measures parent-on-child wrench in the site local frame.
        # Negating after rotation yields the external wrench applied ON the tool in world frame.
        R_site = data.site_xmat[self._ft_site_id].reshape(3, 3)
        p_site = data.site_xpos[self._ft_site_id]
        f_world = -(R_site @ f_local)
        t_site_world = -(R_site @ t_local)

        # Analytically remove static gravity wrench of all bodies below the wrist sensor,
        # optionally using perturbed (m_est, c_est^F) to model calibration error (eq. 2.6).
        if self.compensate_tool_gravity and self._tool_body_ids:
            g = model.opt.gravity
            if self._payload_mass_error == 0.0 and not np.any(self._payload_com_error_local):
                for body_id in self._tool_body_ids:
                    mass = float(model.body_mass[body_id])
                    if mass <= 0.0:
                        continue
                    fg = mass * g
                    f_world = f_world - fg
                    t_site_world = t_site_world - np.cross(data.xipos[body_id] - p_site, fg)
            else:
                m_true = 0.0
                first_moment_world = np.zeros(3, dtype=np.float64)
                for body_id in self._tool_body_ids:
                    mass = float(model.body_mass[body_id])
                    if mass <= 0.0:
                        continue
                    m_true += mass
                    first_moment_world += mass * (data.xipos[body_id] - p_site)
                if m_true > 0.0:
                    c_true_local = R_site.T @ (first_moment_world / m_true)
                    m_est = m_true - self._payload_mass_error
                    c_est_local = c_true_local - self._payload_com_error_local
                    fg_est = m_est * g
                    f_world = f_world - fg_est
                    t_site_world = t_site_world - np.cross(R_site @ c_est_local, fg_est)

        # Transport torque from flange sensor origin to TCP so it matches wrench_jac directly.
        if self.wrench_at_tcp:
            t_world = t_site_world + np.cross(p_site - tcp_pos, f_world)
        else:
            t_world = t_site_world

        return np.concatenate([f_world, t_world])

    def read(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rng: np.random.Generator | None = None,
    ) -> SensorReading:
        q = data.qpos[self._qpos_ids].copy()
        dq = data.qvel[self._dof_ids].copy()
        tau_measured = data.qfrc_actuator[self._dof_ids].copy()

        tcp_pos, tcp_quat = get_site_pose(model, data, self._tcp_site_id)
        J = get_site_jacobian(model, data, self._tcp_site_id, self._dof_ids)  # (6, 7)
        tcp_vel = J @ dq

        # Ideal wrist F/T sensor transformed to world-frame external wrench at TCP.
        raw_ft = self._read_world_ft_wrench(model, data, tcp_pos)

        # Jacobian-transpose pseudoinverse wrench estimate from contact/constraint torques.
        tau_ext = data.qfrc_constraint[self._dof_ids]
        jjt = J @ J.T + 1e-6 * np.eye(6, dtype=np.float64)
        raw_jac = np.linalg.solve(jjt, J @ tau_ext)

        # Apply optional LPF + bias + noise.
        alpha = self.noise_cfg.lpf_alpha
        if not self._initialized or alpha >= 1.0:
            self._ft_filtered = raw_ft.copy()
            self._jac_filtered = raw_jac.copy()
            self._initialized = True
        else:
            self._ft_filtered = alpha * raw_ft + (1.0 - alpha) * self._ft_filtered
            self._jac_filtered = alpha * raw_jac + (1.0 - alpha) * self._jac_filtered

        wrench_ft = self._ft_filtered + self._ft_bias
        wrench_jac = self._jac_filtered + self._jac_bias

        if rng is not None:
            if self.noise_cfg.force_noise_std > 0.0:
                wrench_ft[:3] += rng.normal(0.0, self.noise_cfg.force_noise_std, size=3)
                wrench_jac[:3] += rng.normal(0.0, self.noise_cfg.force_noise_std, size=3)
            if self.noise_cfg.torque_noise_std > 0.0:
                wrench_ft[3:] += rng.normal(0.0, self.noise_cfg.torque_noise_std, size=3)
                wrench_jac[3:] += rng.normal(0.0, self.noise_cfg.torque_noise_std, size=3)

        return SensorReading(
            q=q,
            dq=dq,
            tau_measured=tau_measured,
            tcp_pos=tcp_pos,
            tcp_quat=tcp_quat,
            tcp_vel=tcp_vel,
            wrench_ft=wrench_ft,
            wrench_jac=wrench_jac,
        )
