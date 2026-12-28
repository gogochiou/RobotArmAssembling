"""Domain randomization, 4-stage curriculum scheduler, and pre-compiled MjModel pool.

Key MuJoCo 4.2 rule (Rev 1.2 Section 4.4):
- Contact friction uses ``max(mu_1, mu_2)``; :class:`DomainRandomizer` therefore
  rewrites ``model.geom_friction[:, 0]`` (and ``solref``) on **BOTH** ``peg`` AND
  ``socket`` / ``socket_plate`` geoms simultaneously!
- Each Windows ``spawn`` worker builds its own pre-compiled ``AssemblyEnv`` pool
  so geometry switching on reset is O(1) with zero recompilation and zero pickling.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Literal

import mujoco
import numpy as np

from controllers.base import BaseController
from controllers.task_impedance import TaskImpedanceConfig, TaskSpaceImpedanceController
from envs.assembly_env import AssemblyEnv
from sim.scene_builder import AssemblySceneConfig
from sim.sensors import SensorNoiseConfig
from sim.workpieces import (
    PEG_BODY,
    SOCKET_BODY,
    InsertWorkpieceConfig,
    peg_insert_rect,
    rod_insert,
)

CurriculumProfile = Literal["rod_only", "generalist"]
WorkpieceKind = Literal[
    "rod_chamf", "rod_tight_02", "rod_no_chamf", "rod_tight_01", "rect_chamf"
]

ALL_WORKPIECE_KINDS: tuple[WorkpieceKind, ...] = (
    "rod_chamf",
    "rod_tight_02",
    "rod_no_chamf",
    "rod_tight_01",
    "rect_chamf",
)

ROD_WORKPIECE_KINDS: tuple[WorkpieceKind, ...] = (
    "rod_chamf",
    "rod_tight_02",
    "rod_no_chamf",
    "rod_tight_01",
)


def make_workpiece_spec(kind: WorkpieceKind) -> InsertWorkpieceConfig:
    """Return canonical :class:`InsertWorkpieceConfig` for a geometry pool key."""
    if kind == "rod_chamf":
        return rod_insert(clearance=0.000507)
    if kind == "rod_tight_02":
        return rod_insert(clearance=0.00020)
    if kind == "rod_no_chamf":
        return rod_insert(clearance=0.000507, peg_chamfer=0.0, hole_chamfer=0.0)
    if kind == "rod_tight_01":
        return rod_insert(clearance=0.00010)
    if kind == "rect_chamf":
        return peg_insert_rect(clearance=0.000507, socket_yaw_range=math.radians(15.0))
    raise ValueError(f"Unknown workpiece kind: {kind!r}.")


def workpiece_kinds_for_profile(profile: CurriculumProfile) -> tuple[WorkpieceKind, ...]:
    if profile == "rod_only":
        return ROD_WORKPIECE_KINDS
    if profile == "generalist":
        return ALL_WORKPIECE_KINDS
    raise ValueError(f"Unknown curriculum profile: {profile!r}.")


@dataclass(frozen=True)
class CurriculumStageSpec:
    """Domain randomization bounds and promotion criteria for one curriculum stage."""

    stage: int
    name: str
    workpiece_probs: dict[WorkpieceKind, float]
    offset_xy_range: float
    offset_z_range: float
    offset_tilt_range: float
    offset_yaw_range: float
    friction_range: tuple[float, float]
    solref_timeconst_range: tuple[float, float]
    stiffness_scale_range: tuple[float, float]
    residual_force_bias_range: float
    residual_torque_bias_range: float
    force_noise_std: float
    torque_noise_std: float
    force_limit_range: tuple[float, float]
    promote_success_rate: float = 0.85
    promote_window: int = 100


def build_curriculum_stages(profile: CurriculumProfile = "generalist") -> tuple[CurriculumStageSpec, ...]:
    """Return the 4-stage curriculum schedule for ``rod_only`` or ``generalist``."""
    stage0 = CurriculumStageSpec(
        stage=0,
        name="basic_align",
        workpiece_probs={"rod_chamf": 1.0},
        offset_xy_range=0.003,
        offset_z_range=0.0,
        offset_tilt_range=0.0,
        offset_yaw_range=0.0,
        friction_range=(0.75, 0.75),
        solref_timeconst_range=(0.005, 0.005),
        stiffness_scale_range=(1.0, 1.0),
        residual_force_bias_range=0.0,
        residual_torque_bias_range=0.0,
        force_noise_std=0.0,
        torque_noise_std=0.0,
        force_limit_range=(15.0, 15.0),
    )
    stage1 = CurriculumStageSpec(
        stage=1,
        name="rod_6dof",
        workpiece_probs={"rod_chamf": 1.0},
        offset_xy_range=0.005,
        offset_z_range=0.002,
        offset_tilt_range=math.radians(3.5),
        offset_yaw_range=0.0,
        friction_range=(0.50, 0.95),
        solref_timeconst_range=(0.004, 0.007),
        stiffness_scale_range=(0.95, 1.05),
        residual_force_bias_range=0.0,
        residual_torque_bias_range=0.0,
        force_noise_std=0.0,
        torque_noise_std=0.0,
        force_limit_range=(12.0, 16.0),
    )
    if profile == "rod_only":
        stage2 = CurriculumStageSpec(
            stage=2,
            name="rod_hard_geom",
            workpiece_probs={
                "rod_chamf": 0.35,
                "rod_tight_02": 0.30,
                "rod_no_chamf": 0.35,
            },
            offset_xy_range=0.005,
            offset_z_range=0.002,
            offset_tilt_range=math.radians(3.5),
            offset_yaw_range=0.0,
            friction_range=(0.45, 1.00),
            solref_timeconst_range=(0.004, 0.008),
            stiffness_scale_range=(0.90, 1.10),
            residual_force_bias_range=0.15,
            residual_torque_bias_range=0.003,
            force_noise_std=0.08,
            torque_noise_std=0.001,
            force_limit_range=(10.0, 18.0),
        )
        stage3 = CurriculumStageSpec(
            stage=3,
            name="rod_full_dr",
            workpiece_probs={
                "rod_chamf": 0.25,
                "rod_tight_02": 0.25,
                "rod_no_chamf": 0.25,
                "rod_tight_01": 0.25,
            },
            offset_xy_range=0.005,
            offset_z_range=0.002,
            offset_tilt_range=math.radians(3.5),
            offset_yaw_range=0.0,
            friction_range=(0.40, 1.00),
            solref_timeconst_range=(0.004, 0.008),
            stiffness_scale_range=(0.85, 1.15),
            residual_force_bias_range=0.25,
            residual_torque_bias_range=0.005,
            force_noise_std=0.15,
            torque_noise_std=0.002,
            force_limit_range=(8.0, 18.0),
            promote_success_rate=0.92,
        )
        return (stage0, stage1, stage2, stage3)

    if profile == "generalist":
        stage2 = CurriculumStageSpec(
            stage=2,
            name="mixed_geom_no_chamf",
            workpiece_probs={
                "rod_chamf": 0.25,
                "rod_tight_02": 0.20,
                "rod_no_chamf": 0.25,
                "rect_chamf": 0.30,
            },
            offset_xy_range=0.005,
            offset_z_range=0.002,
            offset_tilt_range=math.radians(3.5),
            offset_yaw_range=math.radians(15.0),
            friction_range=(0.45, 1.00),
            solref_timeconst_range=(0.004, 0.008),
            stiffness_scale_range=(0.90, 1.10),
            residual_force_bias_range=0.15,
            residual_torque_bias_range=0.003,
            force_noise_std=0.08,
            torque_noise_std=0.001,
            force_limit_range=(10.0, 18.0),
        )
        stage3 = CurriculumStageSpec(
            stage=3,
            name="generalist_full_dr",
            workpiece_probs={
                "rod_chamf": 0.20,
                "rod_tight_02": 0.20,
                "rod_no_chamf": 0.20,
                "rod_tight_01": 0.15,
                "rect_chamf": 0.25,
            },
            offset_xy_range=0.005,
            offset_z_range=0.002,
            offset_tilt_range=math.radians(3.5),
            offset_yaw_range=math.radians(15.0),
            friction_range=(0.40, 1.00),
            solref_timeconst_range=(0.004, 0.008),
            stiffness_scale_range=(0.85, 1.15),
            residual_force_bias_range=0.25,
            residual_torque_bias_range=0.005,
            force_noise_std=0.15,
            torque_noise_std=0.002,
            force_limit_range=(8.0, 18.0),
            promote_success_rate=0.92,
        )
        return (stage0, stage1, stage2, stage3)

    raise ValueError(f"Unknown curriculum profile: {profile!r}.")


@dataclass
class DomainRandConfig:
    """Wrapper config for :class:`DomainRandomizer`."""

    profile: CurriculumProfile = "generalist"
    initial_stage: int = 0
    stages: tuple[CurriculumStageSpec, ...] | None = None

    def resolved_stages(self) -> tuple[CurriculumStageSpec, ...]:
        return build_curriculum_stages(self.profile) if self.stages is None else self.stages


@dataclass
class EpisodeDomainParams:
    """Realized per-episode randomization sample."""

    workpiece_kind: WorkpieceKind
    offset_6d: np.ndarray  # (6,) [du, dv, dw, droll, dpitch, dyaw]
    friction: float
    solref_timeconst: float
    stiffness_scale: np.ndarray  # (4,) [s_uv, s_n, s_tilt, s_yaw]
    residual_bias_W: np.ndarray  # (6,) post-tare [bf_x, bf_y, bf_z, bt_x, bt_y, bt_z]
    force_noise_std: float
    torque_noise_std: float
    force_limit_n: float
    expected_axial_uncertainty: float
    extras: dict[str, float] = field(default_factory=dict)


class CurriculumScheduler:
    """Tracks rolling episode success rates and manages Stage 0 -> Stage 3 promotions."""

    def __init__(
        self,
        profile: CurriculumProfile = "generalist",
        initial_stage: int = 0,
        stages: tuple[CurriculumStageSpec, ...] | None = None,
    ) -> None:
        self.profile = profile
        self.stages = build_curriculum_stages(profile) if stages is None else stages
        self._stage: int = 0
        self._history: deque[float] = deque(maxlen=self.stages[0].promote_window)
        self.set_stage(initial_stage)

    @property
    def stage(self) -> int:
        return self._stage

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def stage_spec(self) -> CurriculumStageSpec:
        return self.stages[self._stage]

    @property
    def success_rate(self) -> float:
        if not self._history:
            return 0.0
        return float(sum(self._history) / len(self._history))

    @property
    def num_recorded(self) -> int:
        return len(self._history)

    def set_stage(self, stage: int) -> None:
        if not (0 <= int(stage) < len(self.stages)):
            raise ValueError(
                f"stage must be in [0, {len(self.stages) - 1}], got {stage!r}."
            )
        self._stage = int(stage)
        self._history = deque(maxlen=self.stages[self._stage].promote_window)

    def record_episode(self, success: bool) -> bool:
        """Record one episode outcome and return ``True`` if promoted to next stage."""
        self._history.append(1.0 if success else 0.0)
        return self.promote_if_ready()

    def promote_if_ready(self) -> bool:
        spec = self.stage_spec
        if (
            self._stage < len(self.stages) - 1
            and len(self._history) >= spec.promote_window
            and self.success_rate >= spec.promote_success_rate
        ):
            self.set_stage(self._stage + 1)
            return True
        return False


class DomainRandomizer:
    """Samples and applies in-place MuJoCo domain randomization to ``peg + socket``."""

    def __init__(self, cfg: DomainRandConfig | None = None) -> None:
        self.cfg = cfg or DomainRandConfig()
        self._geom_cache: dict[str, tuple[int, ...]] = {}

    def get_contact_geom_ids(
        self,
        model: mujoco.MjModel,
        cache_key: str | None = None,
    ) -> tuple[int, ...]:
        """Collect all geom IDs belonging to ``peg``, ``socket``, and ``socket_plate``."""
        if cache_key is not None and cache_key in self._geom_cache:
            return self._geom_cache[cache_key]

        target_bodies: set[int] = set()
        for name in (PEG_BODY, SOCKET_BODY, "socket_plate"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                target_bodies.add(int(bid))

        geom_ids = tuple(
            gid
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) in target_bodies
        )
        if cache_key is not None:
            self._geom_cache[cache_key] = geom_ids
        return geom_ids

    def sample_episode_params(
        self,
        stage_spec: CurriculumStageSpec,
        rng: np.random.Generator,
        *,
        workpiece_kind_override: WorkpieceKind | None = None,
        offset_override: tuple[float, ...] | np.ndarray | None = None,
        force_limit_override: float | None = None,
        workpiece_symmetry_map: dict[WorkpieceKind, int] | None = None,
    ) -> EpisodeDomainParams:
        """Sample all per-episode domain parameters for ``stage_spec``."""
        if workpiece_kind_override is not None:
            kind: WorkpieceKind = workpiece_kind_override
        else:
            kinds = list(stage_spec.workpiece_probs.keys())
            probs = np.array([stage_spec.workpiece_probs[k] for k in kinds], dtype=np.float64)
            probs /= np.sum(probs)
            kind = kinds[int(rng.choice(len(kinds), p=probs))]

        if workpiece_symmetry_map is not None and kind in workpiece_symmetry_map:
            sym = int(workpiece_symmetry_map[kind])
        else:
            sym = 2 if kind == "rect_chamf" else 0

        if offset_override is not None:
            arr = np.asarray(offset_override, dtype=np.float64).reshape(-1)
            if arr.shape == (3,):
                offset_6d = np.array([arr[0], arr[1], 0.0, 0.0, 0.0, arr[2]], dtype=np.float64)
            elif arr.shape == (6,):
                offset_6d = arr.copy()
            else:
                raise ValueError(f"offset_override must have shape (3,) or (6,), got {arr.shape}.")
        else:
            du = float(rng.uniform(-stage_spec.offset_xy_range, stage_spec.offset_xy_range))
            dv = float(rng.uniform(-stage_spec.offset_xy_range, stage_spec.offset_xy_range))
            dw = (
                float(rng.uniform(-stage_spec.offset_z_range, stage_spec.offset_z_range))
                if stage_spec.offset_z_range > 0.0
                else 0.0
            )
            droll = (
                float(rng.uniform(-stage_spec.offset_tilt_range, stage_spec.offset_tilt_range))
                if stage_spec.offset_tilt_range > 0.0
                else 0.0
            )
            dpitch = (
                float(rng.uniform(-stage_spec.offset_tilt_range, stage_spec.offset_tilt_range))
                if stage_spec.offset_tilt_range > 0.0
                else 0.0
            )
            dyaw = (
                float(rng.uniform(-stage_spec.offset_yaw_range, stage_spec.offset_yaw_range))
                if (stage_spec.offset_yaw_range > 0.0 and sym > 0)
                else 0.0
            )
            offset_6d = np.array([du, dv, dw, droll, dpitch, dyaw], dtype=np.float64)

        mu_lo, mu_hi = stage_spec.friction_range
        friction = float(rng.uniform(mu_lo, mu_hi)) if mu_hi > mu_lo else float(mu_lo)

        sr_lo, sr_hi = stage_spec.solref_timeconst_range
        solref_tc = float(rng.uniform(sr_lo, sr_hi)) if sr_hi > sr_lo else float(sr_lo)

        ks_lo, ks_hi = stage_spec.stiffness_scale_range
        stiffness_scale = (
            rng.uniform(ks_lo, ks_hi, size=4).astype(np.float64)
            if ks_hi > ks_lo
            else np.full(4, float(ks_lo), dtype=np.float64)
        )

        residual_bias = np.zeros(6, dtype=np.float64)
        if stage_spec.residual_force_bias_range > 0.0:
            rf = stage_spec.residual_force_bias_range
            residual_bias[:3] = rng.uniform(-rf, rf, size=3)
        if stage_spec.residual_torque_bias_range > 0.0:
            rt = stage_spec.residual_torque_bias_range
            residual_bias[3:] = rng.uniform(-rt, rt, size=3)

        if force_limit_override is not None:
            f_lim = float(force_limit_override)
        else:
            fl_lo, fl_hi = stage_spec.force_limit_range
            f_lim = float(rng.uniform(fl_lo, fl_hi)) if fl_hi > fl_lo else float(fl_lo)

        return EpisodeDomainParams(
            workpiece_kind=kind,
            offset_6d=offset_6d,
            friction=friction,
            solref_timeconst=solref_tc,
            stiffness_scale=stiffness_scale,
            residual_bias_W=residual_bias,
            force_noise_std=float(stage_spec.force_noise_std),
            torque_noise_std=float(stage_spec.torque_noise_std),
            force_limit_n=f_lim,
            expected_axial_uncertainty=float(stage_spec.offset_z_range),
        )

    def apply_to_model(
        self,
        model: mujoco.MjModel,
        params: EpisodeDomainParams,
        *,
        cache_key: str | None = None,
    ) -> tuple[int, ...]:
        """Simultaneously write ``geom_friction[:, 0]`` and ``geom_solref[:, 0]`` on peg + socket."""
        geom_ids = self.get_contact_geom_ids(model, cache_key=cache_key)
        for gid in geom_ids:
            model.geom_friction[gid, 0] = params.friction
            model.geom_solref[gid, 0] = params.solref_timeconst
            model.geom_solref[gid, 1] = 1.0
        return geom_ids


def make_default_rl_controller(inertia_update_stride: int = 5) -> TaskSpaceImpedanceController:
    """Default torque-mode ``impedance_se3`` controller tuned for fast RL training (Q4)."""
    return TaskSpaceImpedanceController(
        TaskImpedanceConfig(
            damping_mode="inertia_shaped",
            use_active_rcc=True,
            nullspace="dynamic",
            joint_limit_avoidance_kp=5.0,
            inertia_update_stride=inertia_update_stride,
        )
    )


def build_env_pool(
    workpiece_kinds: tuple[WorkpieceKind, ...],
    *,
    controller_factory: Callable[[], BaseController] | None = None,
    inertia_update_stride: int = 5,
    nominal_socket_pos: tuple[float, float, float] | None = None,
    nominal_socket_quat: tuple[float, float, float, float] | None = None,
    initial_qpos: tuple[float, ...] | None = None,
    disable_arm_collisions: bool = True,
    seed: int = 0,
) -> dict[WorkpieceKind, AssemblyEnv]:
    """Pre-compile an in-process pool of :class:`AssemblyEnv` instances (O(1) switching)."""
    pool: dict[WorkpieceKind, AssemblyEnv] = {}
    for idx, kind in enumerate(workpiece_kinds):
        wp = make_workpiece_spec(kind)
        ctrl = (
            make_default_rl_controller(inertia_update_stride=inertia_update_stride)
            if controller_factory is None
            else controller_factory()
        )
        scene_kwargs: dict[str, object] = {
            "actuation_mode": ctrl.actuation_mode,
            "workpiece": wp,
            "disable_arm_collisions": disable_arm_collisions,
        }
        if nominal_socket_pos is not None:
            scene_kwargs["nominal_socket_pos"] = nominal_socket_pos
        if nominal_socket_quat is not None:
            scene_kwargs["nominal_socket_quat"] = nominal_socket_quat
        if initial_qpos is not None:
            scene_kwargs["initial_qpos"] = initial_qpos

        scene_cfg = AssemblySceneConfig(**scene_kwargs)  # type: ignore[arg-type]
        noise_cfg = SensorNoiseConfig(lpf_alpha=1.0)
        env = AssemblyEnv(
            controller=ctrl,
            scene_cfg=scene_cfg,
            noise_cfg=noise_cfg,
            seed=seed + idx,
        )
        pool[kind] = env
    return pool
