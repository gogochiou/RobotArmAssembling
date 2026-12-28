"""Gymnasium environment and Windows spawn-safe parallel VecEnv for Phase 6 RL.

Implements ``AssemblyGymEnv`` (50 Hz policy / 500 Hz physics) with:
- Hover-start randomization ``h_init ~ U(5.0, 8.5) mm`` solved via warm-started
  DLS IK verified collision-free (``ncon == 0``).
- O(1) in-process ``MjModel`` pool switching across workpiece geometries.
- Strict separation of ``terminated`` (sustained ``seated_dwell_steps`` or NaN abort)
  vs. ``truncated`` (``max_episode_steps``), attaching ``info["final_observation"]``
  for Phase 6.2 Truncated GAE Bootstrapping.
- Windows ``spawn``-safe :class:`SubprocAssemblyVecEnv` and :func:`make_vec_env`.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection
from typing import Any, Callable, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from controllers.base import BaseController
from controllers.math_utils import (
    get_arm_indices,
    get_site_jacobian,
    get_site_pose,
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    rotvec_to_quat,
)
from controllers.task_frame import TaskFrame
from envs.assembly_env import AssemblyEnv
from rl.domain_rand import (
    CurriculumProfile,
    CurriculumScheduler,
    DomainRandConfig,
    DomainRandomizer,
    EpisodeDomainParams,
    WorkpieceKind,
    build_env_pool,
    workpiece_kinds_for_profile,
)
from rl.obs_builder import (
    CRITIC_DIM,
    HISTORY_DIM,
    STATE_DIM,
    SE3ObsConfig,
    SE3ObservationBuilder,
    tip_quat_from_tcp,
)
from rl.residual_action import (
    ActionMode,
    BaseMode,
    ResidualActionAdapter,
    ResidualActionConfig,
    validate_controller,
)
from rl.rewards import AssemblyRewardCalculator, RewardConfig
from sim.scene_builder import ARM_JOINT_NAMES, HOME_QPOS, TCP_SITE
from sim.workpieces import MOUTH_SITE, TIP_SITE, socket_origin_from_mouth


@dataclass
class AssemblyGymConfig:
    """Configuration for :class:`AssemblyGymEnv`."""

    action_mode: ActionMode = "vices10d"
    base_mode: BaseMode = "compliant_axial"
    curriculum_profile: CurriculumProfile = "generalist"
    initial_stage: int = 0
    max_episode_steps: int = 300
    seated_dwell_steps: int = 3

    hover_start: bool = True
    hover_clearance_range: tuple[float, float] = (0.0050, 0.0085)  # [m]
    hover_lateral_jitter: float = 0.0005  # [m]
    hover_tilt_jitter: float = math.radians(0.5)  # [rad]

    include_privileged: bool = True
    inertia_update_stride: int = 5
    wrench_source: Literal["ft", "jac"] = "ft"
    randomize_domain: bool = True

    reward_cfg: RewardConfig = field(default_factory=RewardConfig)
    obs_cfg: SE3ObsConfig = field(default_factory=SE3ObsConfig)
    action_cfg: ResidualActionConfig = field(default_factory=ResidualActionConfig)
    domain_rand_cfg: DomainRandConfig = field(default_factory=DomainRandConfig)

    # Optional overrides (keep controller_factory=None for Windows spawn picklability).
    controller_factory: Callable[[], BaseController] | None = None
    nominal_socket_pos: tuple[float, float, float] | None = None
    nominal_socket_quat: tuple[float, float, float, float] | None = None
    initial_qpos: tuple[float, ...] | None = None
    disable_arm_collisions: bool = True

    fixed_workpiece_kind: WorkpieceKind | None = None
    fixed_offset: tuple[float, ...] | None = None
    fixed_force_limit_n: float | None = None
    workpiece_kinds: tuple[WorkpieceKind, ...] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {self.max_episode_steps}.")
        if self.seated_dwell_steps < 1:
            raise ValueError(f"seated_dwell_steps must be >= 1, got {self.seated_dwell_steps}.")
        lo, hi = self.hover_clearance_range
        if lo <= 0.0 or hi < lo:
            raise ValueError(f"hover_clearance_range must satisfy 0 < lo <= hi, got {(lo, hi)!r}.")
        if self.wrench_source not in ("ft", "jac"):
            raise ValueError(f"wrench_source must be 'ft' or 'jac', got {self.wrench_source!r}.")


def _resolve_action_cfg(cfg: AssemblyGymConfig) -> ResidualActionConfig:
    return replace(
        cfg.action_cfg,
        action_mode=cfg.action_mode,
        base_mode=cfg.base_mode,
    )


def _resolve_obs_cfg(cfg: AssemblyGymConfig) -> SE3ObsConfig:
    oc = cfg.obs_cfg
    return SE3ObsConfig(
        history_len=oc.history_len,
        clip_val=oc.clip_val,
        include_privileged=cfg.include_privileged,
        contact_force_threshold=oc.contact_force_threshold,
        contact_debounce_steps=oc.contact_debounce_steps,
        direct_drop_margin=oc.direct_drop_margin,
        pos_scale=oc.pos_scale,
        depth_scale=oc.depth_scale,
        rot_scale=oc.rot_scale,
        vel_scale=oc.vel_scale,
        wrench_scale=oc.wrench_scale,
        tau_axial_scale=oc.tau_axial_scale,
        spring_pos_scale=oc.spring_pos_scale,
        spring_rot_scale=oc.spring_rot_scale,
        force_limit_scale=oc.force_limit_scale,
        hole_depth_scale=oc.hole_depth_scale,
        hist_dp_scale=oc.hist_dp_scale,
        hist_dr_scale=oc.hist_dr_scale,
        priv_offset_scale=oc.priv_offset_scale,
        priv_mu_scale=oc.priv_mu_scale,
        priv_clearance_scale=oc.priv_clearance_scale,
        priv_chamfer_scale=oc.priv_chamfer_scale,
        priv_peak_force_scale=oc.priv_peak_force_scale,
        priv_ncon_scale=oc.priv_ncon_scale,
        priv_q_scale=oc.priv_q_scale,
    )


class AssemblyGymEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    """Gymnasium wrapper over :class:`AssemblyEnv` for SE(3)-invariant Residual RL."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: AssemblyGymConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AssemblyGymConfig()
        self._rng = np.random.default_rng(self.cfg.seed)

        self._obs_cfg = _resolve_obs_cfg(self.cfg)
        self._action_cfg = _resolve_action_cfg(self.cfg)
        self._obs_builder = SE3ObservationBuilder(self._obs_cfg)
        self._adapter = ResidualActionAdapter(self._action_cfg)
        self._reward_calc = AssemblyRewardCalculator(self.cfg.reward_cfg)

        dr_cfg = DomainRandConfig(
            profile=self.cfg.curriculum_profile,
            initial_stage=self.cfg.initial_stage,
            stages=self.cfg.domain_rand_cfg.stages,
        )
        self._randomizer = DomainRandomizer(dr_cfg)
        self._curriculum = CurriculumScheduler(
            profile=self.cfg.curriculum_profile,
            initial_stage=self.cfg.initial_stage,
            stages=self.cfg.domain_rand_cfg.stages,
        )

        if self.cfg.workpiece_kinds is not None:
            pool_kinds = self.cfg.workpiece_kinds
        elif self.cfg.fixed_workpiece_kind is not None:
            pool_kinds = (self.cfg.fixed_workpiece_kind,)
        else:
            pool_kinds = workpiece_kinds_for_profile(self.cfg.curriculum_profile)

        self._pool = build_env_pool(
            pool_kinds,
            controller_factory=self.cfg.controller_factory,
            inertia_update_stride=self.cfg.inertia_update_stride,
            nominal_socket_pos=self.cfg.nominal_socket_pos,
            nominal_socket_quat=self.cfg.nominal_socket_quat,
            initial_qpos=self.cfg.initial_qpos,
            disable_arm_collisions=self.cfg.disable_arm_collisions,
            seed=self.cfg.seed,
        )
        for kind, sub_env in self._pool.items():
            validate_controller(sub_env.controller)
            self._randomizer.get_contact_geom_ids(sub_env.model, cache_key=kind)

        self._sym_map: dict[WorkpieceKind, int] = {
            k: int(e.workpiece.symmetry) for k, e in self._pool.items()
        }
        self._default_kind: WorkpieceKind = pool_kinds[0]
        self._active_kind: WorkpieceKind = self._default_kind
        self._env: AssemblyEnv = self._pool[self._active_kind]
        self._tf: TaskFrame = TaskFrame(
            self._env.nominal_hole_pos, self._env.nominal_hole_quat
        )
        self._ep_params: EpisodeDomainParams | None = None

        # Per-workpiece IK caches & scratch MjData (side-effect free).
        self._ik_data: dict[WorkpieceKind, mujoco.MjData] = {}
        self._ik_meta: dict[WorkpieceKind, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]] = {}
        self._nom_hover_q: dict[WorkpieceKind, np.ndarray] = {}
        for kind, sub_env in self._pool.items():
            self._init_ik_cache(kind, sub_env)

        # Spaces (fixed physical bounds [-5, 5], float32).
        c = float(self._obs_cfg.clip_val)
        obs_spaces: dict[str, spaces.Space[Any]] = {
            "state": spaces.Box(low=-c, high=c, shape=(STATE_DIM,), dtype=np.float32),
            "history": spaces.Box(
                low=-c,
                high=c,
                shape=(self._obs_cfg.history_len, HISTORY_DIM),
                dtype=np.float32,
            ),
        }
        if self._obs_cfg.include_privileged:
            obs_spaces["critic"] = spaces.Box(
                low=-c, high=c, shape=(CRITIC_DIM,), dtype=np.float32
            )
        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._adapter.action_dim,),
            dtype=np.float32,
        )

        self._ep_step: int = 0
        self._seated_dwell_count: int = 0
        self._ep_return: float = 0.0
        self._last_info: dict[str, Any] = {}

    @property
    def curriculum(self) -> CurriculumScheduler:
        return self._curriculum

    @property
    def active_env(self) -> AssemblyEnv:
        return self._env

    @property
    def active_kind(self) -> WorkpieceKind:
        return self._active_kind

    @property
    def active_params(self) -> EpisodeDomainParams | None:
        return self._ep_params

    @property
    def task_frame(self) -> TaskFrame:
        return self._tf

    @property
    def obs_builder(self) -> SE3ObservationBuilder:
        return self._obs_builder

    @property
    def action_adapter(self) -> ResidualActionAdapter:
        return self._adapter

    def set_curriculum_stage(self, stage: int) -> None:
        self._curriculum.set_stage(stage)

    def _init_ik_cache(self, kind: WorkpieceKind, env: AssemblyEnv) -> None:
        scratch = mujoco.MjData(env.model)
        qpos_ids, dof_ids, q_min, q_max = get_arm_indices(env.model, ARM_JOINT_NAMES)
        tcp_id = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        tip_id = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE))
        mouth_id = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, MOUTH_SITE))
        self._ik_data[kind] = scratch
        self._ik_meta[kind] = (
            tcp_id,
            qpos_ids,
            dof_ids,
            q_min + 0.02,
            q_max - 0.02,
            tip_id,
            mouth_id,
            int(env._socket_mocap_id),
        )
        base_q = (
            HOME_QPOS.copy()
            if env.scene_cfg.initial_qpos is None
            else np.asarray(env.scene_cfg.initial_qpos, dtype=np.float64).copy()
        )
        h_lo, h_hi = self.cfg.hover_clearance_range
        h_nom = 0.5 * (h_lo + h_hi)
        tf = TaskFrame(env.nominal_hole_pos, env.nominal_hole_quat)
        q_nom = self._run_dls_ik(
            env=env,
            kind=kind,
            tf=tf,
            q_init=base_q,
            tip_pos_T=np.array([0.0, 0.0, h_nom], dtype=np.float64),
            tilt_u=0.0,
            tilt_v=0.0,
            max_iters=60,
        )
        self._nom_hover_q[kind] = q_nom

    def _run_dls_ik(
        self,
        *,
        env: AssemblyEnv,
        kind: WorkpieceKind,
        tf: TaskFrame,
        q_init: np.ndarray,
        tip_pos_T: np.ndarray,
        tilt_u: float,
        tilt_v: float,
        max_iters: int = 12,
        damping: float = 1e-3,
    ) -> np.ndarray:
        scratch = self._ik_data[kind]
        tcp_id, qpos_ids, dof_ids, q_lo, q_hi, _, _, _ = self._ik_meta[kind]
        q_target = tf.compose_swing_twist_tcp_quat(tilt_u, tilt_v, 0.0)
        p_target = tf.tip_pivot_tcp_pos(tip_pos_T, q_target, env.workpiece.exposed_length)

        q = np.clip(q_init.copy(), q_lo, q_hi)
        eye6 = (damping * damping) * np.eye(6, dtype=np.float64)
        for _ in range(max_iters):
            scratch.qpos[qpos_ids] = q
            mujoco.mj_kinematics(env.model, scratch)
            mujoco.mj_comPos(env.model, scratch)
            pos, quat = get_site_pose(env.model, scratch, tcp_id)
            e_pos = p_target - pos
            e_rot = quat_error_rotvec(q_target, quat)
            if float(np.linalg.norm(e_pos)) < 1e-5 and float(np.linalg.norm(e_rot)) < 1e-4:
                break
            err = np.concatenate([e_pos, e_rot])
            J = get_site_jacobian(env.model, scratch, tcp_id, dof_ids)
            dq = J.T @ np.linalg.solve(J @ J.T + eye6, err)
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.25:
                dq *= 0.25 / max_step
            q = np.clip(q + dq, q_lo, q_hi)
        return q

    def _sample_collision_free_hover_qpos(
        self,
        env: AssemblyEnv,
        kind: WorkpieceKind,
        tf: TaskFrame,
        offset_6d: np.ndarray,
    ) -> np.ndarray:
        scratch = self._ik_data[kind]
        _, qpos_ids, _, _, _, _, _, mocap_id = self._ik_meta[kind]
        du, dv, dw, droll, dpitch, dyaw = offset_6d
        q_delta = rotvec_to_quat(np.array([droll, dpitch, dyaw], dtype=np.float64))
        q_mouth_true = quat_normalize(quat_mul(env._nominal_socket_quat, q_delta))
        p_mouth_true = env._nominal_hole_pos + env._nominal_R_T @ np.array(
            [du, dv, dw], dtype=np.float64
        )
        p_socket_true = socket_origin_from_mouth(
            p_mouth_true, q_mouth_true, env.workpiece.socket_height
        )
        scratch.mocap_pos[mocap_id] = p_socket_true
        scratch.mocap_quat[mocap_id] = q_mouth_true

        h_lo, h_hi = self.cfg.hover_clearance_range
        h_init = float(self._rng.uniform(h_lo, h_hi))
        lj = float(self.cfg.hover_lateral_jitter)
        tj = float(self.cfg.hover_tilt_jitter)
        du_j = float(self._rng.uniform(-lj, lj)) if lj > 0.0 else 0.0
        dv_j = float(self._rng.uniform(-lj, lj)) if lj > 0.0 else 0.0
        tu_j = float(self._rng.uniform(-tj, tj)) if tj > 0.0 else 0.0
        tv_j = float(self._rng.uniform(-tj, tj)) if tj > 0.0 else 0.0

        q_nom = self._nom_hover_q[kind]
        q_try = self._run_dls_ik(
            env=env,
            kind=kind,
            tf=tf,
            q_init=q_nom,
            tip_pos_T=np.array([du_j, dv_j, h_init], dtype=np.float64),
            tilt_u=tu_j,
            tilt_v=tv_j,
            max_iters=14,
        )
        scratch.qpos[qpos_ids] = q_try
        scratch.qvel[:] = 0.0
        mujoco.mj_forward(env.model, scratch)
        if int(scratch.ncon) == 0:
            return q_try

        # Safe fallback: maximum hover height with zero lateral/tilt jitter.
        q_safe = self._run_dls_ik(
            env=env,
            kind=kind,
            tf=tf,
            q_init=q_nom,
            tip_pos_T=np.array([0.0, 0.0, h_hi], dtype=np.float64),
            tilt_u=0.0,
            tilt_v=0.0,
            max_iters=25,
        )
        scratch.qpos[qpos_ids] = q_safe
        scratch.qvel[:] = 0.0
        mujoco.mj_forward(env.model, scratch)
        if int(scratch.ncon) != 0:
            raise RuntimeError(
                f"Hover-start IK fallback collided (ncon={scratch.ncon}) for kind={kind!r}, "
                f"offset_6d={offset_6d}."
            )
        return q_safe

    def _peg_z_in_mouth(self) -> np.ndarray:
        _, _, _, _, _, tip_id, mouth_id, _ = self._ik_meta[self._active_kind]
        R_tip = self._env.data.site_xmat[tip_id].reshape(3, 3)
        R_mouth = self._env.data.site_xmat[mouth_id].reshape(3, 3)
        return R_mouth.T @ R_tip[:, 2]

    def _build_env_obs(
        self,
        *,
        obs_raw: Any,
        info: dict[str, Any],
        prev_action: np.ndarray,
        is_reset: bool,
    ) -> dict[str, np.ndarray]:
        wp = self._env.workpiece
        params = self._ep_params
        assert params is not None
        q_tip = tip_quat_from_tcp(obs_raw.tcp_quat)
        p_tip_T = self._tf.world_to_task_pos(
            self._tf.tip_pos_world(obs_raw.tcp_pos, obs_raw.tcp_quat, wp.exposed_length)
        )
        e_ref = self._adapter.spring_deflection_task(p_tip_T, q_tip)
        eff_k = self._adapter.eff_log_k_norm
        kwargs: dict[str, Any] = {
            "obs": obs_raw,
            "tf": self._tf,
            "exposed_length": wp.exposed_length,
            "hole_depth": wp.hole_depth,
            "symmetry": wp.symmetry,
            "force_limit_n": params.force_limit_n,
            "spring_deflection_T": e_ref,
            "eff_log_k_norm": eff_k,
            "prev_action": prev_action,
            "expected_axial_uncertainty": params.expected_axial_uncertainty,
            "wrench_source": self.cfg.wrench_source,
            "wrench_bias_W": params.residual_bias_W,
            "info": info if self._obs_cfg.include_privileged else None,
            "friction": params.friction,
            "clearance": wp.clearance,
            "chamfer_sum": wp.peg_chamfer + wp.hole_chamfer,
        }
        if is_reset:
            return self._obs_builder.reset(**kwargs)
        return self._obs_builder.build(**kwargs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        stage_spec = self._curriculum.stage_spec
        if options and "stage" in options:
            self._curriculum.set_stage(int(options["stage"]))
            stage_spec = self._curriculum.stage_spec

        kind_override = self.cfg.fixed_workpiece_kind
        if options and "workpiece_kind" in options:
            kind_override = options["workpiece_kind"]
        offset_override = self.cfg.fixed_offset
        if options and "offset" in options:
            offset_override = options["offset"]
        f_lim_override = self.cfg.fixed_force_limit_n
        if options and "force_limit_n" in options:
            f_lim_override = float(options["force_limit_n"])

        if self.cfg.randomize_domain:
            params = self._randomizer.sample_episode_params(
                stage_spec,
                self._rng,
                workpiece_kind_override=kind_override,
                offset_override=offset_override,
                force_limit_override=f_lim_override,
                workpiece_symmetry_map=self._sym_map,
            )
        else:
            kind = kind_override if kind_override is not None else self._default_kind
            off_in = np.zeros(6, dtype=np.float64) if offset_override is None else np.asarray(offset_override, dtype=np.float64).reshape(-1)
            if off_in.shape == (3,):
                off_6d = np.array([off_in[0], off_in[1], 0.0, 0.0, 0.0, off_in[2]], dtype=np.float64)
            elif off_in.shape == (6,):
                off_6d = off_in.copy()
            else:
                raise ValueError(f"offset must have shape (3,) or (6,), got {off_in.shape}.")
            f_lim = (
                float(f_lim_override)
                if f_lim_override is not None
                else float(0.5 * sum(stage_spec.force_limit_range))
            )
            params = EpisodeDomainParams(
                workpiece_kind=kind,
                offset_6d=off_6d,
                friction=float(self._pool[kind].workpiece.friction),
                solref_timeconst=0.005,
                stiffness_scale=np.ones(4, dtype=np.float64),
                residual_bias_W=np.zeros(6, dtype=np.float64),
                force_noise_std=0.0,
                torque_noise_std=0.0,
                force_limit_n=f_lim,
                expected_axial_uncertainty=float(stage_spec.offset_z_range) if offset_override is None else 0.0,
            )

        if params.workpiece_kind not in self._pool:
            raise ValueError(
                f"Sampled workpiece_kind={params.workpiece_kind!r} not in pre-compiled pool "
                f"{tuple(self._pool.keys())!r}."
            )

        self._active_kind = params.workpiece_kind
        self._env = self._pool[self._active_kind]
        self._ep_params = params

        # Apply in-place friction + solref to BOTH peg and socket geoms simultaneously.
        if self.cfg.randomize_domain:
            self._randomizer.apply_to_model(
                self._env.model, params, cache_key=self._active_kind
            )
        self._env.sensors.noise_cfg.force_noise_std = params.force_noise_std
        self._env.sensors.noise_cfg.torque_noise_std = params.torque_noise_std
        self._env.sensors.noise_cfg.force_bias_range = 0.0
        self._env.sensors.noise_cfg.torque_bias_range = 0.0
        self._env.sensors.noise_cfg.lpf_alpha = 1.0

        self._tf = TaskFrame(self._env.nominal_hole_pos, self._env.nominal_hole_quat)

        q0: np.ndarray | None = None
        if self.cfg.hover_start:
            q0 = self._sample_collision_free_hover_qpos(
                self._env, self._active_kind, self._tf, params.offset_6d
            )

        env_seed = int(self._rng.integers(0, 2**31 - 1))
        obs_raw = self._env.reset(offset=params.offset_6d, qpos=q0, seed=env_seed)
        info = self._env.get_info()

        wp = self._env.workpiece
        q_tip = tip_quat_from_tcp(obs_raw.tcp_quat)
        p_tip_T = self._tf.world_to_task_pos(
            self._tf.tip_pos_world(obs_raw.tcp_pos, obs_raw.tcp_quat, wp.exposed_length)
        )
        self._adapter.reset(
            self._tf,
            p_tip_T,
            q_tip,
            exposed_length=wp.exposed_length,
            hole_depth=wp.hole_depth,
            stiffness_scale=params.stiffness_scale,
        )
        self._reward_calc.reset(
            info,
            hole_depth=wp.hole_depth,
            symmetry=wp.symmetry,
            peg_z_in_mouth=self._peg_z_in_mouth(),
        )

        self._ep_step = 0
        self._seated_dwell_count = 0
        self._ep_return = 0.0
        self._last_info = dict(info)

        obs = self._build_env_obs(
            obs_raw=obs_raw,
            info=info,
            prev_action=np.zeros(10, dtype=np.float64),
            is_reset=True,
        )
        out_info: dict[str, Any] = {
            **info,
            "workpiece_kind": self._active_kind,
            "force_limit_n": params.force_limit_n,
            "friction": params.friction,
            "stage": self._curriculum.stage,
            "is_success": False,
        }
        return obs, out_info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._ep_params is None:
            raise RuntimeError("AssemblyGymEnv.reset() must be called before step().")

        wp = self._env.workpiece
        # Current tip position from last simulator state (strictly proprioceptive).
        tcp_id = self._ik_meta[self._active_kind][0]
        tcp_pos_cur, tcp_quat_cur = get_site_pose(self._env.model, self._env.data, tcp_id)
        p_tip_cur_T = self._tf.world_to_task_pos(
            self._tf.tip_pos_world(tcp_pos_cur, tcp_quat_cur, wp.exposed_length)
        )

        cmd, a_pad = self._adapter.apply(
            action,
            p_tip_cur_T,
            d_rel=self._obs_builder.d_rel,
            dt=self._env.dt,
            is_contacted=self._obs_builder.is_contacted,
            expected_axial_uncertainty=self._ep_params.expected_axial_uncertainty,
        )
        obs_raw, info = self._env.step(cmd)
        self._ep_step += 1

        active_wrench = obs_raw.wrench_jac if self.cfg.wrench_source == "jac" else obs_raw.wrench_ft
        nan_abort = not (
            bool(np.all(np.isfinite(obs_raw.q)))
            and bool(np.all(np.isfinite(obs_raw.tcp_pos)))
            and bool(np.all(np.isfinite(obs_raw.tcp_quat)))
            and bool(np.all(np.isfinite(obs_raw.tcp_vel)))
            and bool(np.all(np.isfinite(obs_raw.wrench_ft)))
            and bool(np.all(np.isfinite(active_wrench)))
        )

        if nan_abort:
            terminated = True
            truncated = False
            is_success = False
            reward = -self.cfg.reward_cfg.w_coll
            terms: dict[str, float] = {"total": float(reward), "nan_abort": 1.0}
            obs = {
                k: np.zeros(s.shape, dtype=np.float32)  # type: ignore[union-attr]
                for k, s in self.observation_space.spaces.items()  # type: ignore[attr-defined]
            }
            info_out: dict[str, Any] = {
                **info,
                "is_success": False,
                "nan_abort": True,
                "workpiece_kind": self._active_kind,
                "force_limit_n": self._ep_params.force_limit_n,
                "friction": self._ep_params.friction,
                "stage": self._curriculum.stage,
                "reward_terms": terms,
            }
            self._ep_return += reward
            return obs, float(reward), terminated, truncated, info_out

        if bool(info["is_inserted"]):
            self._seated_dwell_count += 1
        else:
            self._seated_dwell_count = 0

        is_success = self._seated_dwell_count >= self.cfg.seated_dwell_steps
        terminated = bool(is_success)
        truncated = bool((not terminated) and (self._ep_step >= self.cfg.max_episode_steps))

        reward, terms = self._reward_calc.compute(
            info,
            a_pad,
            hole_depth=wp.hole_depth,
            symmetry=wp.symmetry,
            clearance=wp.clearance,
            chamfer_sum=wp.peg_chamfer + wp.hole_chamfer,
            force_limit_n=self._ep_params.force_limit_n,
            is_success=is_success,
            peg_z_in_mouth=self._peg_z_in_mouth(),
        )
        if not math.isfinite(reward):
            terminated = True
            truncated = False
            is_success = False
            reward = -self.cfg.reward_cfg.w_coll
            nan_abort = True
            terms = {"total": float(reward), "nan_abort": 1.0}
            obs = {
                k: np.zeros(s.shape, dtype=np.float32)  # type: ignore[union-attr]
                for k, s in self.observation_space.spaces.items()  # type: ignore[attr-defined]
            }
        else:
            obs = self._build_env_obs(
                obs_raw=obs_raw,
                info=info,
                prev_action=a_pad,
                is_reset=False,
            )
        self._ep_return += reward
        self._last_info = dict(info)

        info_out = {
            **info,
            "is_success": bool(is_success),
            "nan_abort": bool(nan_abort),
            "workpiece_kind": self._active_kind,
            "force_limit_n": self._ep_params.force_limit_n,
            "friction": self._ep_params.friction,
            "stage": self._curriculum.stage,
            "reward_terms": terms,
        }
        if truncated:
            info_out["final_observation"] = {k: v.copy() for k, v in obs.items()}
        return obs, float(reward), terminated, truncated, info_out

    def close(self) -> None:
        self._pool.clear()
        self._ik_data.clear()


def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = obs_list[0].keys()
    return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}


def _worker_loop(
    conn: Connection,
    cfg: AssemblyGymConfig,
    seed: int,
) -> None:
    """Top-level Windows ``spawn``-safe worker loop."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    worker_cfg = AssemblyGymConfig(**{**cfg.__dict__, "seed": int(seed)})
    env = AssemblyGymEnv(worker_cfg)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(seed=payload)
                conn.send((obs, info))
            elif cmd == "step":
                obs, reward, terminated, truncated, info = env.step(payload)
                if terminated or truncated:
                    ep_info = {
                        "r": float(env._ep_return),
                        "l": int(env._ep_step),
                        "is_success": bool(info.get("is_success", False)),
                        "peak_force_500hz": float(info.get("episode_peak_contact_force", 0.0)),
                        "stage": int(env.curriculum.stage),
                    }
                    final_obs = info.get("final_observation", {k: v.copy() for k, v in obs.items()})
                    info["episode"] = ep_info
                    info["final_observation"] = final_obs
                    obs, _ = env.reset()
                conn.send((obs, float(reward), bool(terminated), bool(truncated), info))
            elif cmd == "set_stage":
                env.set_curriculum_stage(int(payload))
                conn.send(env.curriculum.stage)
            elif cmd == "get_spaces":
                conn.send((env.observation_space, env.action_space))
            elif cmd == "close":
                env.close()
                conn.send(None)
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}.")
    except EOFError:
        pass
    finally:
        env.close()
        conn.close()


class SyncAssemblyVecEnv:
    """Single-process vectorized wrapper sharing the exact API of :class:`SubprocAssemblyVecEnv`."""

    def __init__(self, num_envs: int, cfg: AssemblyGymConfig, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self._envs = [
            AssemblyGymEnv(AssemblyGymConfig(**{**cfg.__dict__, "seed": int(seed) + i}))
            for i in range(self.num_envs)
        ]
        self.observation_space = self._envs[0].observation_space
        self.action_space = self._envs[0].action_space
        self._closed = False

    def reset(
        self, seed: int | None = None
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        obs_list: list[dict[str, np.ndarray]] = []
        infos: list[dict[str, Any]] = []
        for i, env in enumerate(self._envs):
            env_seed = None if seed is None else int(seed) + i
            obs, info = env.reset(seed=env_seed)
            obs_list.append(obs)
            infos.append(info)
        return _stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
    ]:
        obs_list: list[dict[str, np.ndarray]] = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminateds = np.empty(self.num_envs, dtype=bool)
        truncateds = np.empty(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        for i, env in enumerate(self._envs):
            obs, reward, term, trunc, info = env.step(actions[i])
            if term or trunc:
                info["episode"] = {
                    "r": float(env._ep_return),
                    "l": int(env._ep_step),
                    "is_success": bool(info.get("is_success", False)),
                    "peak_force_500hz": float(info.get("episode_peak_contact_force", 0.0)),
                    "stage": int(env.curriculum.stage),
                }
                info["final_observation"] = info.get(
                    "final_observation", {k: v.copy() for k, v in obs.items()}
                )
                obs, _ = env.reset()
            obs_list.append(obs)
            rewards[i] = float(reward)
            terminateds[i] = bool(term)
            truncateds[i] = bool(trunc)
            infos.append(info)
        return _stack_obs(obs_list), rewards, terminateds, truncateds, infos

    def set_curriculum_stage(self, stage: int) -> None:
        for env in self._envs:
            env.set_curriculum_stage(int(stage))

    def close(self) -> None:
        if not self._closed:
            for env in self._envs:
                env.close()
            self._closed = True


class SubprocAssemblyVecEnv:
    """Windows ``spawn``-safe multi-process vectorized environment."""

    def __init__(self, num_envs: int, cfg: AssemblyGymConfig, seed: int = 0) -> None:
        if cfg.controller_factory is not None:
            raise ValueError(
                "SubprocAssemblyVecEnv requires cfg.controller_factory=None for Windows spawn picklability."
            )
        self.num_envs = int(num_envs)
        ctx = mp.get_context("spawn")
        self._parent_conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._closed = False

        try:
            for i in range(self.num_envs):
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(child_conn, cfg, int(seed) + i * 10007),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._parent_conns.append(parent_conn)
                self._procs.append(proc)

            self._parent_conns[0].send(("get_spaces", None))
            self.observation_space, self.action_space = self._parent_conns[0].recv()
        except Exception:
            self.close()
            raise

    def reset(
        self, seed: int | None = None
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        for i, conn in enumerate(self._parent_conns):
            env_seed = None if seed is None else int(seed) + i * 10007
            conn.send(("reset", env_seed))
        results = [conn.recv() for conn in self._parent_conns]
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return _stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
    ]:
        arr = np.asarray(actions, dtype=np.float32)
        for i, conn in enumerate(self._parent_conns):
            conn.send(("step", arr[i]))
        results = [conn.recv() for conn in self._parent_conns]
        obs_list = [r[0] for r in results]
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminateds = np.array([r[2] for r in results], dtype=bool)
        truncateds = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        return _stack_obs(obs_list), rewards, terminateds, truncateds, infos

    def set_curriculum_stage(self, stage: int) -> None:
        for conn in self._parent_conns:
            conn.send(("set_stage", int(stage)))
        for conn in self._parent_conns:
            conn.recv()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._parent_conns:
            try:
                conn.send(("close", None))
                conn.recv()
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)


def make_vec_env(
    num_envs: int,
    cfg: AssemblyGymConfig | None = None,
    *,
    seed: int = 0,
    force_subproc: bool = False,
) -> SyncAssemblyVecEnv | SubprocAssemblyVecEnv:
    """Create a sync (``num_envs=1``) or Windows spawn-safe subprocess VecEnv."""
    resolved = cfg or AssemblyGymConfig()
    if int(num_envs) < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
    if int(num_envs) == 1 and not force_subproc:
        return SyncAssemblyVecEnv(1, resolved, seed=seed)
    return SubprocAssemblyVecEnv(int(num_envs), resolved, seed=seed)
