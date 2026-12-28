"""Phase 6 SE(3)-invariant Residual RL building blocks.

Pure NumPy/MuJoCo modules (``obs_builder``, ``residual_action``, ``rewards``,
``domain_rand``) import cleanly even when ``gymnasium``/``torch`` are absent.
``gym_env`` exports are loaded lazily to preserve lightweight compatibility.
"""

from __future__ import annotations

from rl.domain_rand import (
    ALL_WORKPIECE_KINDS,
    ROD_WORKPIECE_KINDS,
    CurriculumProfile,
    CurriculumScheduler,
    CurriculumStageSpec,
    DomainRandConfig,
    DomainRandomizer,
    EpisodeDomainParams,
    WorkpieceKind,
    build_curriculum_stages,
    build_env_pool,
    make_default_rl_controller,
    make_workpiece_spec,
    workpiece_kinds_for_profile,
)
from rl.obs_builder import (
    CRITIC_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
    SE3ObsConfig,
    SE3ObservationBuilder,
    compute_priv_pose_errors,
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

__all__ = [
    "ALL_WORKPIECE_KINDS",
    "ActionMode",
    "AssemblyGymConfig",
    "AssemblyGymEnv",
    "AssemblyRewardCalculator",
    "BaseMode",
    "CRITIC_DIM",
    "CurriculumProfile",
    "CurriculumScheduler",
    "CurriculumStageSpec",
    "DomainRandConfig",
    "DomainRandomizer",
    "EpisodeDomainParams",
    "HISTORY_DIM",
    "HISTORY_LEN",
    "ROD_WORKPIECE_KINDS",
    "ResidualActionAdapter",
    "ResidualActionConfig",
    "RewardConfig",
    "SE3ObsConfig",
    "SE3ObservationBuilder",
    "STATE_DIM",
    "SubprocAssemblyVecEnv",
    "SyncAssemblyVecEnv",
    "WorkpieceKind",
    "build_curriculum_stages",
    "build_env_pool",
    "compute_priv_pose_errors",
    "make_default_rl_controller",
    "make_vec_env",
    "make_workpiece_spec",
    "tip_quat_from_tcp",
    "validate_controller",
    "workpiece_kinds_for_profile",
]


def __getattr__(name: str) -> object:
    if name in (
        "AssemblyGymConfig",
        "AssemblyGymEnv",
        "SubprocAssemblyVecEnv",
        "SyncAssemblyVecEnv",
        "make_vec_env",
    ):
        from rl import gym_env

        return getattr(gym_env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
