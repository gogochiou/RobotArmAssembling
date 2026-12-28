"""Phase 6.3 standalone zero-vision SE(3) Residual RL deployment policy (Rev 1.2).

Deploys an actor-only checkpoint produced by Phase 6.2 inside the existing
:class:`policies.base.BasePolicy` contract with:
- Full self-contained checkpoint config fidelity (loads ``obs_cfg`` and
  ``action_cfg``, including ``base_mode`` and all ``spiral_*`` parameters).
- Strict no-vision, zero-ground-truth isolation (uses only ``Observation``
  proprioception/wrench + nominal hole pose + static workpiece metadata).
- Torque-mode impedance controller guard (rejects position-mode ``DiffIK``).
- Clean 3-phase lifecycle:
  1. ``APPROACH`` (reusing Phase 5 ``body_frame`` / ``multi_pose_lsq`` tare,
     then clean history/adapter reset at ``h = 6.0 mm`` hover handoff).
  2. ``RL_DOCK`` (50 Hz deterministic ``mu_theta(state, history)`` + Passive
     VICES stiffness + Safety Shield).
  3. Low-force-tolerant no-vision ``SEATED`` hold (prevents 55 s timeout
     deadlocks when RL seats gently).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from controllers.base import ActionCommand, BaseController
from controllers.math_utils import (
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_rotate_z,
    quat_to_mat,
    quat_to_rotvec,
    rotvec_to_quat,
    swing_twist_axis,
)
from controllers.task_frame import TaskFrame

_Z_UNIT = np.array([0.0, 0.0, 1.0], dtype=np.float64)
from envs.base_arm_env import Observation
from planning.trajectory import MultiWaypointTrajectory, Waypoint
from policies.base import BasePolicy
from policies.docking_common import (
    TareMode,
    WrenchSource,
    build_gravity_bias_regressor,
)


def _require_torch_and_rl() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import PyTorch and RL modules so Phase 1-5 remain torch-free."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "RLResidualPolicy requires PyTorch and the optional 'rl' extra. "
            "Install them with: uv sync --extra rl"
        ) from exc

    from rl.networks import load_actor_checkpoint
    from rl.obs_builder import SE3ObsConfig, SE3ObservationBuilder, tip_quat_from_tcp
    from rl.residual_action import (
        ResidualActionAdapter,
        ResidualActionConfig,
        validate_controller,
    )

    return (
        torch,
        load_actor_checkpoint,
        SE3ObsConfig,
        SE3ObservationBuilder,
        tip_quat_from_tcp,
        (ResidualActionAdapter, ResidualActionConfig, validate_controller),
    )


@dataclass
class RLResidualPolicyConfig:
    """Configuration for :class:`RLResidualPolicy` (Rev 1.2 Phase 6.3)."""

    checkpoint_path: str | Path
    device: str = "cpu"
    force_limit_n: float = 14.0
    wrench_source: WrenchSource = "ft"

    # Static workpiece metadata (known a priori; zero ground-truth offset leak).
    peg_exposed_length: float = 0.035  # [m]
    hole_depth: float = 0.025  # [m]
    workpiece_symmetry: int = 0
    expected_axial_uncertainty: float = 0.0  # [m]

    # Free-space APPROACH & online wrench/payload calibration (Phase 5 parity).
    auto_tare: bool = True
    tare_mode: TareMode = "body_frame"
    hover_clearance: float = 0.006  # [m] matches training h_init ~ U(5.0, 8.5) mm
    multi_pose_hover_clearance: float = 0.025  # [m]
    multi_pose_tilt_rad: float = math.radians(20.0)
    multi_pose_move_duration: float = 0.55  # [s]
    multi_pose_dwell_time: float = 0.45  # [s]
    approach_max_lin_vel: float = 0.055  # [m/s]
    approach_min_duration: float = 0.75  # [s]
    approach_hold_time: float = 0.16  # [s]
    approach_stiffness: tuple[float, ...] = (600.0, 600.0, 600.0, 45.0, 45.0, 45.0)

    # Low-force-tolerant no-vision SEATED detector (Rev 1.2 Sec 5 Phase 6.3).
    seated_depth_ratio_force: float = 0.95
    seated_vel_thresh_force: float = 0.0010  # [m/s]
    seated_min_force_n: float = 0.4  # [N]
    seated_debounce_force: int = 4

    seated_depth_ratio_low_force: float = 0.97
    seated_vel_thresh_low_force: float = 0.0005  # [m/s]
    seated_debounce_low_force: int = 5

    seated_hold_stiffness: tuple[float, ...] = (240.0, 240.0, 500.0, 35.0, 35.0, 35.0)
    seated_target_force_n: float = 1.5  # [N] gentle compliant seat preload

    # Soft-landing envelope near nominal hole floor (bridges 95% train stop vs physical floor seat).
    soft_landing_depth_ratio: float = 0.88

    # Safety Shield (extreme force, tilt, or non-finite fault guard).
    safety_force_limit_n: float = 42.0  # [N] 50 Hz wrench norm trip threshold
    safety_force_debounce_steps: int = 2
    safety_tilt_rad: float = math.radians(16.0)  # [rad] 2x action tilt clamp
    safety_retreat_dist: float = 0.003  # [m] retract upward along +z_T
    safety_cooldown_steps: int = 8
    safety_stiffness: tuple[float, ...] = (180.0, 180.0, 300.0, 18.0, 18.0, 18.0)

    dt: float = 0.02  # [s]

    def __post_init__(self) -> None:
        if self.tare_mode not in ("world_static", "body_frame", "multi_pose_lsq"):
            raise ValueError(
                f"tare_mode must be 'world_static', 'body_frame', or 'multi_pose_lsq', "
                f"got {self.tare_mode!r}."
            )
        if self.wrench_source not in ("ft", "jac"):
            raise ValueError(
                f"wrench_source must be 'ft' or 'jac', got {self.wrench_source!r}."
            )
        if self.force_limit_n <= 0.0:
            raise ValueError(f"force_limit_n must be positive, got {self.force_limit_n}.")


class RLResidualPolicy(BasePolicy):
    """Standalone zero-vision SE(3) Residual RL policy with Passive VICES."""

    def __init__(
        self,
        cfg: RLResidualPolicyConfig,
        *,
        controller: BaseController | None = None,
    ) -> None:
        self.cfg = cfg
        (
            torch,
            load_actor_checkpoint,
            _SE3ObsConfig,
            SE3ObservationBuilder,
            tip_quat_from_tcp,
            (ResidualActionAdapter, _ResidualActionConfig, validate_controller),
        ) = _require_torch_and_rl()

        self._torch = torch
        self._tip_quat_from_tcp = tip_quat_from_tcp
        self._validate_controller = validate_controller

        model, obs_cfg, action_cfg, metadata = load_actor_checkpoint(
            cfg.checkpoint_path, device=cfg.device
        )
        self._model = model
        self._model.eval()
        self._device = torch.device(cfg.device)
        self._metadata = dict(metadata)

        # Enforce zero privileged / no-vision obs strictly, while preserving all
        # checkpoint-embedded normalization scales & history dimensions.
        self._obs_cfg = replace(obs_cfg, include_privileged=False)
        # Preserve base_mode, action_mode, bounds, LPF alpha, AND all v2 spiral_* params!
        self._action_cfg = replace(
            action_cfg,
            dt=float(cfg.dt),
            exposed_length=float(cfg.peg_exposed_length),
            hole_depth=float(cfg.hole_depth),
        )
        self._obs_builder = SE3ObservationBuilder(self._obs_cfg)
        self._adapter = ResidualActionAdapter(self._action_cfg)

        if controller is not None:
            self.attach_controller(controller)

        # Runtime state.
        self._state: str = "APPROACH"
        self._tf: TaskFrame = TaskFrame(np.zeros(3, dtype=np.float64))
        self._q_target: np.ndarray = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        self._q_cmd: np.ndarray = self._q_target.copy()
        self._approach_traj: MultiWaypointTrajectory | None = None
        self._t0: float = 0.0
        self._prev_time: float = 0.0
        self._step_count: int = 0

        # Online tare / gravity calibration state (Phase 5 parity).
        self._tare_samples: list[np.ndarray] = []
        self._tare_rots: list[np.ndarray] = []
        self._wrench_bias: np.ndarray = np.zeros(6, dtype=np.float64)
        self._bias_f_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._bias_tau_tilde_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._lsq_samples: list[list[tuple[np.ndarray, np.ndarray]]] = [[], [], []]
        self._cal_theta: np.ndarray | None = None
        self._tare_done: bool = False

        # RL docking lifecycle & diagnostics.
        self._rl_dock_start_step: int | None = None
        self._rl_dock_start_time: float | None = None
        self._rl_dock_end_time: float | None = None
        self._rl_dock_steps: int = 0
        self._rl_dock_time_s: float | None = None
        self._prev_action: np.ndarray = np.zeros(10, dtype=np.float64)
        self._current_stiffness_4d: np.ndarray = self._k4_from_6d(cfg.approach_stiffness)

        # Seating debounce & hold state.
        self._seat_force_count: int = 0
        self._seat_low_force_count: int = 0
        self._seat_direct_drop_count: int = 0
        self._seat_tip_T: np.ndarray | None = None
        self._seat_quat_W: np.ndarray | None = None

        # Safety shield state.
        self._shield_force_count: int = 0
        self._shield_cooldown: int = 0
        self._shield_hold_pos_W: np.ndarray | None = None
        self._shield_hold_quat_W: np.ndarray | None = None
        self._safety_shield_trips: int = 0

    @staticmethod
    def _k4_from_6d(vals: tuple[float, ...] | np.ndarray) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64).reshape(6)
        return np.array([arr[0], arr[2], arr[3], arr[5]], dtype=np.float64)

    def attach_controller(self, controller: BaseController) -> None:
        """Validate and bind torque-mode controller (rejects stiff ``DiffIK``)."""
        self._validate_controller(controller)

    def configure_for_scenario(self, scenario: Any) -> None:
        """Duck-typed ``BenchmarkRunner`` hook injecting static scenario metadata only."""
        wp = scenario.workpiece
        self.cfg.expected_axial_uncertainty = float(scenario.offset_z_range)
        self.cfg.workpiece_symmetry = int(wp.symmetry)
        self.cfg.peg_exposed_length = float(wp.exposed_length)
        self.cfg.hole_depth = float(wp.hole_depth)
        self.cfg.wrench_source = scenario.wrench_source
        self._action_cfg = replace(
            self._action_cfg,
            exposed_length=float(wp.exposed_length),
            hole_depth=float(wp.hole_depth),
        )
        self._adapter.cfg = self._action_cfg
        self._adapter._exposed_length = float(wp.exposed_length)
        self._adapter._hole_depth = float(wp.hole_depth)
        noise_cfg = getattr(scenario, "noise_cfg", None)
        if noise_cfg is not None and (
            float(getattr(noise_cfg, "payload_mass_error_range", 0.0)) > 0.0
            or float(getattr(noise_cfg, "payload_com_error_range", 0.0)) > 0.0
        ):
            self.cfg.tare_mode = "multi_pose_lsq"

    @property
    def state(self) -> str:
        """Current policy phase (``APPROACH``, ``RL_DOCK``, or ``SEATED``)."""
        return self._state

    @property
    def phase(self) -> str:
        """Alias for :attr:`state`."""
        return self._state

    @property
    def is_seated(self) -> bool:
        """Whether the low-force-tolerant no-vision seated detector has latched."""
        return self._state == "SEATED"

    @property
    def rl_dock_start_step(self) -> int | None:
        return self._rl_dock_start_step

    @property
    def rl_dock_steps(self) -> int:
        return self._rl_dock_steps

    @property
    def rl_dock_time_s(self) -> float | None:
        """Pure ``RL_DOCK`` duration [s] excluding ``APPROACH``/tare & seated hold."""
        if self._rl_dock_time_s is not None:
            return self._rl_dock_time_s
        if self._rl_dock_start_time is not None and self._rl_dock_end_time is not None:
            return max(0.0, self._rl_dock_end_time - self._rl_dock_start_time)
        return None

    @property
    def current_stiffness_4d(self) -> np.ndarray:
        """Current nominal 4D stiffness ``[k_uv, k_n, k_tilt, k_yaw]``."""
        return self._current_stiffness_4d.copy()

    @property
    def safety_shield_trips(self) -> int:
        return self._safety_shield_trips

    @property
    def obs_cfg(self) -> Any:
        return self._obs_cfg

    @property
    def action_cfg(self) -> Any:
        return self._action_cfg

    @property
    def cal_theta(self) -> np.ndarray | None:
        return None if self._cal_theta is None else self._cal_theta.copy()

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _raw_wrench(self, obs: Observation) -> np.ndarray:
        if self.cfg.wrench_source == "jac":
            return np.asarray(obs.wrench_jac, dtype=np.float64).reshape(6)
        return np.asarray(obs.wrench_ft, dtype=np.float64).reshape(6)

    def _subtract_calibration(self, obs: Observation, raw_tcp_W: np.ndarray) -> np.ndarray:
        if not self.cfg.auto_tare:
            return raw_tcp_W
        if self.cfg.tare_mode == "multi_pose_lsq" and self._cal_theta is not None:
            R_F = quat_to_mat(obs.tcp_quat)
            return raw_tcp_W - (build_gravity_bias_regressor(R_F) @ self._cal_theta)
        if self.cfg.tare_mode == "body_frame" and self._tare_done:
            R_F = quat_to_mat(obs.tcp_quat)
            bias_W = np.concatenate(
                [R_F @ self._bias_f_local, R_F @ self._bias_tau_tilde_local]
            )
            return raw_tcp_W - bias_W
        if self.cfg.tare_mode == "world_static" and self._tare_done:
            return raw_tcp_W - self._wrench_bias
        return raw_tcp_W

    def _finalize_calibration(self) -> None:
        if not self.cfg.auto_tare or self._tare_done:
            return
        if self.cfg.tare_mode == "multi_pose_lsq":
            A_blocks: list[np.ndarray] = []
            b_blocks: list[np.ndarray] = []
            for pose_samples in self._lsq_samples:
                if not pose_samples:
                    continue
                R_sum = np.zeros((3, 3), dtype=np.float64)
                w_sum = np.zeros(6, dtype=np.float64)
                for R_k, w_k in pose_samples:
                    R_sum += R_k
                    w_sum += w_k
                n = float(len(pose_samples))
                U, _, Vt = np.linalg.svd(R_sum / n)
                R_avg = U @ Vt
                if float(np.linalg.det(R_avg)) < 0.0:
                    U[:, -1] *= -1.0
                    R_avg = U @ Vt
                A_blocks.append(build_gravity_bias_regressor(R_avg))
                b_blocks.append(w_sum / n)
            if len(A_blocks) == 3:
                A = np.vstack(A_blocks)
                b = np.concatenate(b_blocks)
                theta, *_ = np.linalg.lstsq(A, b, rcond=None)
                self._cal_theta = theta.astype(np.float64)
                self._tare_done = True
                return
            if A_blocks:
                self._tare_samples = [w for ps in self._lsq_samples for _, w in ps]
                self._tare_rots = [R for ps in self._lsq_samples for R, _ in ps]

        if not self._tare_samples:
            return
        mean_w = np.mean(self._tare_samples, axis=0)
        if self.cfg.tare_mode == "world_static":
            self._wrench_bias = mean_w
        else:
            R_sum = np.sum(self._tare_rots, axis=0)
            U, _, Vt = np.linalg.svd(R_sum)
            R_0 = U @ Vt
            if float(np.linalg.det(R_0)) < 0.0:
                U[:, -1] *= -1.0
                R_0 = U @ Vt
            self._bias_f_local = R_0.T @ mean_w[:3]
            self._bias_tau_tilde_local = R_0.T @ mean_w[3:]
        self._tare_done = True

    def _compliance_offset(self) -> np.ndarray:
        return np.array([0.0, 0.0, float(self.cfg.peg_exposed_length)], dtype=np.float64)

    def _step_dt(self, obs: Observation) -> float:
        dt = float(obs.time - self._prev_time)
        self._prev_time = float(obs.time)
        if dt <= 1e-6 or dt > 0.2:
            return float(self.cfg.dt)
        return dt

    def _tip_kinematics_task(self, obs: Observation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_tcp = quat_normalize(obs.tcp_quat)
        q_tip = self._tip_quat_from_tcp(q_tcp)
        r_W = quat_rotate_z(q_tcp, float(self.cfg.peg_exposed_length))
        p_tip_W = np.asarray(obs.tcp_pos, dtype=np.float64).reshape(3) + r_W
        p_tip_T = self._tf.world_to_task_pos(p_tip_W)
        tcp_vel = np.asarray(obs.tcp_vel, dtype=np.float64).reshape(6)
        v_tip_W = tcp_vel[:3] + np.cross(tcp_vel[3:], r_W)
        v_tip_T = self._tf.world_to_task_vec(v_tip_W)
        return p_tip_T, q_tip, v_tip_T

    def _calibrated_fn_task(self, obs: Observation) -> tuple[float, float]:
        q_tcp = quat_normalize(obs.tcp_quat)
        w_tcp_cal = self._subtract_calibration(obs, self._raw_wrench(obs))
        w_tip_T = self._tf.wrench_world_tcp_to_tip_task(
            w_tcp_cal, q_tcp, float(self.cfg.peg_exposed_length)
        )
        return float(w_tip_T[2]), float(np.linalg.norm(w_tip_T[:3]))

    def _obs_is_finite(self, obs: Observation) -> bool:
        return bool(
            np.all(np.isfinite(obs.tcp_pos))
            and np.all(np.isfinite(obs.tcp_quat))
            and np.all(np.isfinite(obs.tcp_vel))
            and np.all(np.isfinite(self._raw_wrench(obs)))
        )

    def reset(self, obs: Observation) -> None:
        if obs.nominal_hole_pos is None:
            raise ValueError(
                "RLResidualPolicy requires obs.nominal_hole_pos (use AssemblyEnv)."
            )
        hole_quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if obs.nominal_hole_quat is None
            else np.asarray(obs.nominal_hole_quat, dtype=np.float64)
        )
        self._tf = TaskFrame(obs.nominal_hole_pos, hole_quat)
        self._q_target = self._tf.target_tcp_quat
        self._q_cmd = self._q_target.copy()

        self._state = "APPROACH"
        self._t0 = float(obs.time)
        self._prev_time = float(obs.time)
        self._step_count = 0

        L_exp = float(self.cfg.peg_exposed_length)
        p_hover = self._tf.hover_tcp_pos(L_exp, float(self.cfg.hover_clearance))

        if self.cfg.auto_tare and self.cfg.tare_mode == "multi_pose_lsq":
            h_cal = max(float(self.cfg.multi_pose_hover_clearance), float(self.cfg.hover_clearance))
            tip_cal_T = np.array([0.0, 0.0, h_cal], dtype=np.float64)
            tilt = float(self.cfg.multi_pose_tilt_rad)
            q_cal_0 = self._q_target.copy()
            q_cal_1 = quat_normalize(
                quat_mul(rotvec_to_quat(np.array([tilt, 0.0, 0.0])), self._q_target)
            )
            q_cal_2 = quat_normalize(
                quat_mul(rotvec_to_quat(np.array([0.0, tilt, 0.0])), self._q_target)
            )
            move_dur = float(self.cfg.multi_pose_move_duration)
            dwell = float(self.cfg.multi_pose_dwell_time)
            waypoints = [
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_0, L_exp),
                    quat=q_cal_0,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_1, L_exp),
                    quat=q_cal_1,
                    duration=move_dur,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=self._tf.tip_pivot_tcp_pos(tip_cal_T, q_cal_2, L_exp),
                    quat=q_cal_2,
                    duration=move_dur,
                    hold_time=dwell,
                ),
                Waypoint(
                    pos=p_hover,
                    quat=self._q_target,
                    duration=move_dur,
                    hold_time=float(self.cfg.approach_hold_time),
                ),
            ]
        else:
            waypoints = [
                Waypoint(
                    pos=p_hover,
                    quat=self._q_target,
                    hold_time=float(self.cfg.approach_hold_time),
                )
            ]

        self._approach_traj = MultiWaypointTrajectory(
            start_pos=obs.tcp_pos,
            start_quat=obs.tcp_quat,
            waypoints=waypoints,
            max_lin_vel=float(self.cfg.approach_max_lin_vel),
            min_segment_duration=float(self.cfg.approach_min_duration),
        )

        self._tare_samples = []
        self._tare_rots = []
        self._wrench_bias = np.zeros(6, dtype=np.float64)
        self._bias_f_local = np.zeros(3, dtype=np.float64)
        self._bias_tau_tilde_local = np.zeros(3, dtype=np.float64)
        self._lsq_samples = [[], [], []]
        self._cal_theta = None
        self._tare_done = False

        self._rl_dock_start_step = None
        self._rl_dock_start_time = None
        self._rl_dock_end_time = None
        self._rl_dock_steps = 0
        self._rl_dock_time_s = None
        self._prev_action = np.zeros(10, dtype=np.float64)
        self._current_stiffness_4d = self._k4_from_6d(self.cfg.approach_stiffness)

        self._seat_force_count = 0
        self._seat_low_force_count = 0
        self._seat_direct_drop_count = 0
        self._seat_tip_T = None
        self._seat_quat_W = None

        self._shield_force_count = 0
        self._shield_cooldown = 0
        self._shield_hold_pos_W = None
        self._shield_hold_quat_W = None
        self._safety_shield_trips = 0

        self._obs_builder.reset_history_state()

    def _enter_rl_dock(self, obs: Observation) -> ActionCommand:
        """Finalize tare and perform a clean zero-transient handoff into ``RL_DOCK``."""
        self._finalize_calibration()
        p_tip_T, q_tip, _ = self._tip_kinematics_task(obs)
        # Re-anchor adapter & history cleanly at the stationary hover pose.
        self._adapter.reset(
            self._tf,
            p_tip_T,
            q_tip,
            exposed_length=float(self.cfg.peg_exposed_length),
            hole_depth=float(self.cfg.hole_depth),
        )
        self._prev_action = np.zeros(10, dtype=np.float64)
        self._obs_builder.reset(
            obs=obs,
            tf=self._tf,
            exposed_length=float(self.cfg.peg_exposed_length),
            hole_depth=float(self.cfg.hole_depth),
            symmetry=int(self.cfg.workpiece_symmetry),
            force_limit_n=float(self.cfg.force_limit_n),
            spring_deflection_T=self._adapter.spring_deflection_task(p_tip_T, q_tip),
            eff_log_k_norm=self._adapter.eff_log_k_norm,
            prev_action=self._prev_action,
            expected_axial_uncertainty=float(self.cfg.expected_axial_uncertainty),
            wrench_source=self.cfg.wrench_source,
            bias_subtractor=self._subtract_calibration,
            info=None,
        )
        self._state = "RL_DOCK"
        self._rl_dock_start_step = self._step_count
        self._rl_dock_start_time = float(obs.time)
        self._rl_dock_end_time = float(obs.time)
        self._rl_dock_steps = 0
        self._rl_dock_time_s = None
        self._current_stiffness_4d = self._adapter.eff_stiffness_4d.copy()
        self._q_cmd = self._q_target.copy()
        return ActionCommand(
            mode="pose",
            pos=self._tf.tip_pivot_tcp_pos(
                p_tip_T, self._q_cmd, float(self.cfg.peg_exposed_length)
            ),
            quat=self._q_cmd.copy(),
            stiffness=self._adapter.eff_stiffness_6d.copy(),
            task_quat=self._tf.quat,
            compliance_offset_local=self._compliance_offset(),
        )

    def _step_approach(self, obs: Observation) -> ActionCommand:
        assert self._approach_traj is not None
        t_rel = float(obs.time - self._t0)
        sample = self._approach_traj.sample(t_rel)

        if self.cfg.auto_tare and not self._tare_done:
            if self.cfg.tare_mode == "multi_pose_lsq" and sample.segment_idx < 3:
                _, t_move_end, t_end = self._approach_traj.segment_timing(sample.segment_idx)
                hold_time = t_end - t_move_end
                if t_rel >= t_move_end + 0.35 * hold_time:
                    self._lsq_samples[sample.segment_idx].append(
                        (quat_to_mat(obs.tcp_quat), self._raw_wrench(obs).copy())
                    )
            elif self.cfg.tare_mode != "multi_pose_lsq":
                t_move_end = self._approach_traj.total_duration - float(self.cfg.approach_hold_time)
                if t_rel >= t_move_end + 0.3 * float(self.cfg.approach_hold_time):
                    self._tare_samples.append(self._raw_wrench(obs).copy())
                    self._tare_rots.append(quat_to_mat(obs.tcp_quat))

        if sample.finished:
            return self._enter_rl_dock(obs)

        k_arr = np.asarray(self.cfg.approach_stiffness, dtype=np.float64)
        self._current_stiffness_4d = self._k4_from_6d(k_arr)
        return ActionCommand(
            mode="pose",
            pos=sample.pos,
            quat=sample.quat,
            vel=sample.vel,
            stiffness=k_arr,
            task_quat=self._tf.quat,
            compliance_offset_local=self._compliance_offset(),
        )

    def _trigger_safety_shield(
        self,
        obs: Observation,
        p_tip_T: np.ndarray,
        *,
        is_tilt_trip: bool = False,
        q_tip: np.ndarray | None = None,
    ) -> ActionCommand:
        """Retract safely along ``+z_T`` with softened impedance and reset residual windup."""
        self._safety_shield_trips += 1
        self._shield_cooldown = max(1, int(self.cfg.safety_cooldown_steps))
        self._shield_force_count = 0

        safe_tip_T = np.array(
            [
                float(np.clip(p_tip_T[0], -self._action_cfg.box_uv, self._action_cfg.box_uv)),
                float(np.clip(p_tip_T[1], -self._action_cfg.box_uv, self._action_cfg.box_uv)),
                float(
                    np.clip(
                        p_tip_T[2] + float(self.cfg.safety_retreat_dist),
                        -(float(self.cfg.hole_depth) + self._action_cfg.box_w_bottom_margin),
                        self._action_cfg.box_w_top,
                    )
                ),
            ],
            dtype=np.float64,
        )
        in_bore = float(self._obs_builder.d_rel) > 0.002
        quat_finite = bool(np.all(np.isfinite(obs.tcp_quat)))
        if in_bore and quat_finite and (not is_tilt_trip):
            # Hold converged in-bore orientation on force overload (no wall torsion snap!).
            self._q_cmd = quat_normalize(obs.tcp_quat)
        elif in_bore and quat_finite and is_tilt_trip:
            # Clamp ONLY swing/tilt while preserving in-bore twist/yaw.
            q_tip_use = (
                self._tip_quat_from_tcp(quat_normalize(obs.tcp_quat))
                if q_tip is None
                else quat_normalize(q_tip)
            )
            q_rel = quat_mul(quat_inv(self._tf.quat), q_tip_use)
            q_twist = swing_twist_axis(q_rel, _Z_UNIT)
            q_swing = quat_mul(q_rel, quat_inv(q_twist))
            swing_rv = quat_to_rotvec(q_swing)
            twist_rv = quat_to_rotvec(q_twist)
            sw_norm = float(np.linalg.norm(swing_rv[:2]))
            max_t = float(self._action_cfg.max_tilt)
            scale = min(1.0, max_t / sw_norm) if sw_norm > 1e-12 else 1.0
            self._q_cmd = self._tf.compose_swing_twist_tcp_quat(
                float(swing_rv[0]) * scale,
                float(swing_rv[1]) * scale,
                float(twist_rv[2]),
            )
        else:
            self._q_cmd = self._q_target.copy()
        self._shield_hold_quat_W = self._q_cmd.copy()
        self._shield_hold_pos_W = self._tf.tip_pivot_tcp_pos(
            safe_tip_T, self._q_cmd, float(self.cfg.peg_exposed_length)
        )
        q_tip_ref = self._tip_quat_from_tcp(self._q_cmd)
        self._adapter.reset(
            self._tf,
            safe_tip_T,
            q_tip_ref,
            exposed_length=float(self.cfg.peg_exposed_length),
            hole_depth=float(self.cfg.hole_depth),
        )
        self._prev_action = np.zeros(10, dtype=np.float64)
        k_safe = np.asarray(self.cfg.safety_stiffness, dtype=np.float64)
        self._current_stiffness_4d = self._k4_from_6d(k_safe)
        return ActionCommand(
            mode="pose",
            pos=self._shield_hold_pos_W.copy(),
            quat=self._shield_hold_quat_W.copy(),
            stiffness=k_safe,
            task_quat=self._tf.quat,
            compliance_offset_local=self._compliance_offset(),
        )

    def _step_seated(self) -> ActionCommand:
        assert self._seat_tip_T is not None and self._seat_quat_W is not None
        k_seat = np.asarray(self.cfg.seated_hold_stiffness, dtype=np.float64)
        self._current_stiffness_4d = self._k4_from_6d(k_seat)
        k_n = max(float(k_seat[2]), 100.0)
        preload_drop = min(float(self.cfg.seated_target_force_n) / k_n, 0.004)
        ref_tip_T = np.array(
            [self._seat_tip_T[0], self._seat_tip_T[1], self._seat_tip_T[2] - preload_drop],
            dtype=np.float64,
        )
        pos_W = self._tf.tip_pivot_tcp_pos(
            ref_tip_T, self._seat_quat_W, float(self.cfg.peg_exposed_length)
        )
        return ActionCommand(
            mode="pose",
            pos=pos_W,
            quat=self._seat_quat_W.copy(),
            stiffness=k_seat,
            task_quat=self._tf.quat,
            compliance_offset_local=self._compliance_offset(),
        )

    def _update_seated_detector(
        self,
        d_rel: float,
        v_n: float,
        fn: float,
        *,
        tip_w: float,
    ) -> bool:
        H = max(float(self.cfg.hole_depth), 1e-4)
        unc = max(0.0, float(self.cfg.expected_axial_uncertainty))
        w_contact = self._obs_builder.w_contact
        # Chamfer-interior latch guard (strictly no-vision): if first contact latched
        # below -unc inside the chamfer, recover conservative depth lower bound.
        if w_contact is not None and float(w_contact) < -unc:
            d_eff = max(float(d_rel), max(0.0, -float(tip_w) - unc))
        else:
            d_eff = float(d_rel)

        if (
            d_eff >= float(self.cfg.seated_depth_ratio_force) * H
            and abs(v_n) < float(self.cfg.seated_vel_thresh_force)
            and fn >= float(self.cfg.seated_min_force_n)
        ):
            self._seat_force_count += 1
        else:
            self._seat_force_count = 0

        if (
            d_eff >= float(self.cfg.seated_depth_ratio_low_force) * H
            and abs(v_n) < float(self.cfg.seated_vel_thresh_low_force)
        ):
            self._seat_low_force_count += 1
        else:
            self._seat_low_force_count = 0

        # Direct-drop + axial uncertainty guard (mirrors Phase 5 docking_common.py:858-866).
        if (
            bool(self._obs_builder.direct_dropped)
            and unc > 0.0
            and float(d_rel) >= float(self.cfg.seated_depth_ratio_force) * H - unc
            and abs(v_n) < float(self.cfg.seated_vel_thresh_low_force)
            and fn >= float(self.cfg.seated_min_force_n)
        ):
            self._seat_direct_drop_count += 1
        else:
            self._seat_direct_drop_count = 0

        return (
            self._seat_force_count >= int(self.cfg.seated_debounce_force)
            or self._seat_low_force_count >= int(self.cfg.seated_debounce_low_force)
            or self._seat_direct_drop_count >= int(self.cfg.seated_debounce_low_force)
        )

    def act(self, obs: Observation) -> ActionCommand:
        self._step_count += 1
        dt = self._step_dt(obs)

        if not self._obs_is_finite(obs):
            # Command safe nominal hover tip target (never pass TCP pos as tip pos).
            p_safe = np.array([0.0, 0.0, float(self._action_cfg.box_w_top)], dtype=np.float64)
            return self._trigger_safety_shield(obs, p_safe)

        if self._state == "APPROACH":
            return self._step_approach(obs)
        if self._state == "SEATED":
            return self._step_seated()

        # RL_DOCK phase.
        self._rl_dock_steps += 1
        self._rl_dock_end_time = float(obs.time)

        p_tip_T, q_tip, v_tip_T = self._tip_kinematics_task(obs)
        fn, f_norm = self._calibrated_fn_task(obs)

        # Safety shield: exact swing-twist tilt guard (instant) + extreme force guard (debounced).
        q_rel = quat_mul(quat_inv(self._tf.quat), quat_normalize(q_tip))
        q_twist = swing_twist_axis(q_rel, _Z_UNIT)
        q_swing = quat_mul(q_rel, quat_inv(q_twist))
        tilt_err = float(np.linalg.norm(quat_to_rotvec(q_swing)))
        if tilt_err > float(self.cfg.safety_tilt_rad):
            return self._trigger_safety_shield(obs, p_tip_T, is_tilt_trip=True, q_tip=q_tip)

        if f_norm > float(self.cfg.safety_force_limit_n):
            self._shield_force_count += 1
            if self._shield_force_count >= int(self.cfg.safety_force_debounce_steps):
                return self._trigger_safety_shield(obs, p_tip_T)
        else:
            self._shield_force_count = 0

        if self._shield_cooldown > 0:
            self._shield_cooldown -= 1
            k_safe = np.asarray(self.cfg.safety_stiffness, dtype=np.float64)
            self._current_stiffness_4d = self._k4_from_6d(k_safe)
            assert self._shield_hold_pos_W is not None and self._shield_hold_quat_W is not None
            return ActionCommand(
                mode="pose",
                pos=self._shield_hold_pos_W.copy(),
                quat=self._shield_hold_quat_W.copy(),
                stiffness=k_safe,
                task_quat=self._tf.quat,
                compliance_offset_local=self._compliance_offset(),
            )

        # Build strictly no-vision SE(3)-invariant observation (zero GT info).
        rl_obs = self._obs_builder.build(
            obs=obs,
            tf=self._tf,
            exposed_length=float(self.cfg.peg_exposed_length),
            hole_depth=float(self.cfg.hole_depth),
            symmetry=int(self.cfg.workpiece_symmetry),
            force_limit_n=float(self.cfg.force_limit_n),
            spring_deflection_T=self._adapter.spring_deflection_task(p_tip_T, q_tip),
            eff_log_k_norm=self._adapter.eff_log_k_norm,
            prev_action=self._prev_action,
            expected_axial_uncertainty=float(self.cfg.expected_axial_uncertainty),
            wrench_source=self.cfg.wrench_source,
            bias_subtractor=self._subtract_calibration,
            info=None,
        )

        # Low-force-tolerant no-vision SEATED check.
        if self._update_seated_detector(
            d_rel=float(self._obs_builder.d_rel),
            v_n=float(v_tip_T[2]),
            fn=fn,
            tip_w=float(p_tip_T[2]),
        ):
            self._state = "SEATED"
            self._rl_dock_time_s = max(
                0.0, float(obs.time) - (self._rl_dock_start_time or float(obs.time))
            )
            self._seat_tip_T = p_tip_T.copy()
            # Hold converged actual orientation (NEVER snap back to _q_target inside bore!).
            self._seat_quat_W = quat_normalize(obs.tcp_quat)
            self._q_cmd = self._seat_quat_W.copy()
            return self._step_seated()

        # Deterministic actor inference (no Critic tensor, zero exploration noise).
        torch = self._torch
        with torch.inference_mode():
            s_t = torch.from_numpy(rl_obs["state"]).unsqueeze(0).to(self._device)
            h_t = torch.from_numpy(rl_obs["history"]).unsqueeze(0).to(self._device)
            a_det = self._model.act_deterministic(s_t, h_t).squeeze(0).cpu().numpy()

        if not np.all(np.isfinite(a_det)):
            return self._trigger_safety_shield(obs, p_tip_T)

        # Soft-landing shield near hole floor (strictly no-vision d_rel + nominal H_hole):
        # training terminates at 95% depth before floor impact, so clamp downward axial
        # residual in the bottom zone while allowing base_vel_final (1.2 mm/s) gentle seating.
        if (
            float(self.cfg.soft_landing_depth_ratio) < 1.0
            and float(self._obs_builder.d_rel)
            >= float(self.cfg.soft_landing_depth_ratio) * float(self.cfg.hole_depth)
        ):
            a_det = np.array(a_det, dtype=np.float64, copy=True)
            if a_det[2] < 0.0:
                a_det[2] = 0.0

        cmd, a_pad = self._adapter.apply(
            a_det,
            tip_pos_T=p_tip_T,
            d_rel=float(self._obs_builder.d_rel),
            dt=dt,
            is_contacted=bool(self._obs_builder.is_contacted),
            expected_axial_uncertainty=float(self.cfg.expected_axial_uncertainty),
        )
        self._prev_action = a_pad
        self._q_cmd = quat_normalize(cmd.quat)
        self._current_stiffness_4d = self._adapter.eff_stiffness_4d.copy()
        return cmd
