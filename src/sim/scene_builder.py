"""Dynamic MuJoCo scene builder for Franka Emika Panda with dual actuation modes.

Supports both:
- ``actuation_mode="torque"``: replaces Menagerie's position servos with 7 pure
  torque ``<motor>`` actuators (matching ``mjlab_assembly`` / ``robosuite`` / ``mjctrl/opspace``).
- ``actuation_mode="position"``: keeps Menagerie's built-in high-gain position
  servos (matching ``mjctrl/diffik_nullspace`` and position-controlled arms).

Both modes share identical kinematics, gravity compensation, ``tcp``/``flange``
sites, and an ideal 6-axis wrist F/T sensor mounted at the flange body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from sim.workpieces import InsertWorkpieceConfig, rod_insert, socket_origin_from_mouth

ActuationMode = Literal["torque", "position"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANDA_ASSETS_DIR = PROJECT_ROOT / "assets" / "franka_panda"
PANDA_NOHAND_XML = PANDA_ASSETS_DIR / "panda_nohand.xml"
PANDA_HAND_XML = PANDA_ASSETS_DIR / "panda.xml"

ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
EFFORT_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)

# Hand/flange pointing straight down, TCP ~0.45 m in front of the base (matches mjlab_assembly).
HOME_QPOS = np.array([0.0, 0.15, 0.0, -2.45, 0.0, 2.6, 0.7854], dtype=np.float64)

_DEFAULT_SOCKET_HEIGHT = 0.060  # [m] matches rod_insert() / peg_insert_rect()

# IK-verified horizontal side-insertion pose (mouth facing -X, 4.0 cm hover, zero collisions).
# At hover: sigma_min=0.1818, min_joint_margin=26.0 deg; across 64 6-DoF bottom corners:
# sigma_min >= 0.1830, min_joint_margin >= 17.3 deg, ncon=0.
HORIZONTAL_MOUTH_POS: tuple[float, float, float] = (0.55, 0.0, 0.55)
HORIZONTAL_SOCKET_QUAT: tuple[float, float, float, float] = (
    math.cos(-math.pi / 4.0),
    0.0,
    math.sin(-math.pi / 4.0),
    0.0,
)
HORIZONTAL_SOCKET_POS: tuple[float, float, float] = tuple(
    float(v)
    for v in socket_origin_from_mouth(
        HORIZONTAL_MOUTH_POS, HORIZONTAL_SOCKET_QUAT, _DEFAULT_SOCKET_HEIGHT
    )
)
HORIZONTAL_HOME_QPOS = np.array(
    [1.9951, 1.3099, -2.2156, -2.6150, 2.3795, 2.4068, -0.6826], dtype=np.float64
)

# IK-verified 30-deg tilted insertion pose (tilted toward robot, 4.0 cm hover, zero collisions).
# At hover: sigma_min=0.1899, min_joint_margin=29.2 deg; across 32 6-DoF bottom corners:
# sigma_min >= 0.1684, min_joint_margin >= 28.5 deg, ncon=0.
TILTED_30_MOUTH_POS: tuple[float, float, float] = (0.50, 0.0, 0.30)
TILTED_30_SOCKET_QUAT: tuple[float, float, float, float] = (
    math.cos(-math.pi / 12.0),
    0.0,
    math.sin(-math.pi / 12.0),
    0.0,
)
TILTED_30_SOCKET_POS: tuple[float, float, float] = tuple(
    float(v)
    for v in socket_origin_from_mouth(
        TILTED_30_MOUTH_POS, TILTED_30_SOCKET_QUAT, _DEFAULT_SOCKET_HEIGHT
    )
)
TILTED_30_HOME_QPOS = np.array(
    [1.9282, 1.1179, -2.1118, -2.5629, 1.2718, 2.0610, -0.0541], dtype=np.float64
)

TCP_SITE = "tcp"
FLANGE_SITE = "flange"
TARGET_MOCAP_BODY = "target_mocap"
TCP_OFFSET = 0.1034  # [m] flange to TCP offset (matches Franka Hand fingertip center)

WRIST_FORCE_SENSOR = "wrist_force"
WRIST_TORQUE_SENSOR = "wrist_torque"


@dataclass
class PandaSceneConfig:
    """Configuration for building a Franka Panda MuJoCo scene."""

    actuation_mode: ActuationMode = "torque"
    hand: bool = False
    gravcomp: bool = True
    add_floor: bool = True
    add_target_mocap: bool = True
    disable_arm_collisions: bool = True
    timestep: float = 0.002
    impratio: float = 10.0
    iterations: int = 20
    ls_iterations: int = 20
    position_kp: tuple[float, ...] | None = None
    position_kv: tuple[float, ...] | None = None
    initial_qpos: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.initial_qpos is not None and len(self.initial_qpos) != 7:
            raise ValueError(
                f"initial_qpos must have length 7, got {len(self.initial_qpos)}."
            )


def build_panda_spec(cfg: PandaSceneConfig | None = None) -> mujoco.MjSpec:
    """Construct a configured ``mujoco.MjSpec`` for the Franka Panda."""
    cfg = cfg or PandaSceneConfig()
    xml_path = PANDA_HAND_XML if cfg.hand else PANDA_NOHAND_XML
    if not xml_path.exists():
        raise FileNotFoundError(f"Franka Panda XML not found at {xml_path}")

    spec = mujoco.MjSpec.from_file(str(xml_path))

    # Solver & integration parameters (aligned with mjlab_assembly + implicitfast for position servos).
    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = cfg.impratio
    spec.option.iterations = cfg.iterations
    spec.option.ls_iterations = cfg.ls_iterations

    # Remove Menagerie keyframes so actuator edits never trigger ctrl-length mismatches.
    for key in list(spec.keys):
        spec.delete(key)

    # Gravity compensation & optional collision stripping for Phase 1 kinematics.
    for body in spec.bodies:
        if cfg.gravcomp and body.name:
            body.gravcomp = 1.0
        if cfg.disable_arm_collisions and not cfg.hand:
            for geom in body.geoms:
                geom.contype = 0
                geom.conaffinity = 0

    # Configure flange & TCP sites on the attachment (or hand) body.
    tool_body = spec.body("hand" if cfg.hand else "attachment")
    tool_body.add_site(
        name=FLANGE_SITE,
        pos=[0.0, 0.0, 0.0],
        size=[0.005, 0.005, 0.005],
        rgba=[0.1, 0.45, 0.85, 0.6],
    )
    tool_body.add_site(
        name=TCP_SITE,
        pos=[0.0, 0.0, TCP_OFFSET],
        size=[0.006, 0.006, 0.006],
        rgba=[0.9, 0.25, 0.2, 0.9],
    )

    # Ideal 6-axis wrist F/T sensor measuring wrench transmitted between link7 and attachment/hand.
    spec.add_sensor(
        name=WRIST_FORCE_SENSOR,
        type=mujoco.mjtSensor.mjSENS_FORCE,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=FLANGE_SITE,
    )
    spec.add_sensor(
        name=WRIST_TORQUE_SENSOR,
        type=mujoco.mjtSensor.mjSENS_TORQUE,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=FLANGE_SITE,
    )

    # Configure actuators according to actuation_mode.
    if cfg.actuation_mode == "torque":
        for act in list(spec.actuators):
            spec.delete(act)
        for name, limit in zip(ARM_JOINT_NAMES, EFFORT_LIMITS, strict=True):
            act = spec.add_actuator(
                name=f"torque_{name}",
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                target=name,
                ctrllimited=True,
                ctrlrange=[-float(limit), float(limit)],
            )
            act.forcelimited = True
            act.forcerange = [-float(limit), float(limit)]
    elif cfg.actuation_mode == "position":
        # Keep Menagerie's built-in position servos for the 7 arm joints.
        arm_acts = [a for a in spec.actuators if a.target in ARM_JOINT_NAMES]
        if len(arm_acts) != 7:
            raise RuntimeError(f"Expected 7 arm actuators in XML, found {len(arm_acts)}")
        if cfg.position_kp is not None or cfg.position_kv is not None:
            kp_vals = cfg.position_kp or tuple(float(a.gainprm[0]) for a in arm_acts)
            kv_vals = cfg.position_kv or tuple(float(-a.biasprm[2]) for a in arm_acts)
            for act, kp, kv in zip(arm_acts, kp_vals, kv_vals, strict=True):
                act.gainprm[0] = float(kp)
                act.biasprm[1] = -float(kp)
                act.biasprm[2] = -float(kv)
    else:
        raise ValueError(f"Unsupported actuation_mode: {cfg.actuation_mode!r}")

    # Optional visual ground plane.
    if cfg.add_floor:
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.05],
            pos=[0.0, 0.0, 0.0],
            rgba=[0.93, 0.94, 0.96, 1.0],
            contype=0 if cfg.disable_arm_collisions else 1,
            conaffinity=0 if cfg.disable_arm_collisions else 3,
        )

    # Optional visual-only mocap target frame for live trajectory inspection.
    if cfg.add_target_mocap:
        mocap = spec.worldbody.add_body(
            name=TARGET_MOCAP_BODY,
            mocap=True,
            pos=[0.45, 0.0, 0.35],
        )
        mocap.add_geom(
            name="target_sphere",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.012, 0.0, 0.0],
            rgba=[0.1, 0.72, 0.35, 0.55],
            contype=0,
            conaffinity=0,
        )
        # Small RGB axes showing target orientation.
        mocap.add_geom(
            name="target_axis_x",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.045, 0.0, 0.0],
            size=[0.0025, 0.0, 0.0],
            rgba=[0.9, 0.2, 0.2, 0.75],
            contype=0,
            conaffinity=0,
        )
        mocap.add_geom(
            name="target_axis_y",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.045, 0.0],
            size=[0.0025, 0.0, 0.0],
            rgba=[0.15, 0.75, 0.25, 0.75],
            contype=0,
            conaffinity=0,
        )
        mocap.add_geom(
            name="target_axis_z",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.045],
            size=[0.0025, 0.0, 0.0],
            rgba=[0.2, 0.45, 0.95, 0.75],
            contype=0,
            conaffinity=0,
        )

    return spec


def _compile_and_init_panda(
    spec: mujoco.MjSpec,
    cfg: PandaSceneConfig,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile a Panda ``MjSpec`` and initialize state at ``cfg.initial_qpos`` (or ``HOME_QPOS``)."""
    model = spec.compile()
    data = mujoco.MjData(model)

    q0 = HOME_QPOS if cfg.initial_qpos is None else np.asarray(cfg.initial_qpos, dtype=np.float64)
    if q0.shape != (7,):
        raise ValueError(f"initial_qpos must have shape (7,), got {q0.shape}.")
    data.qpos[:7] = q0
    data.qvel[:] = 0.0
    if cfg.actuation_mode == "position":
        data.ctrl[:7] = q0
    else:
        data.ctrl[:7] = 0.0
    mujoco.mj_forward(model, data)

    if cfg.add_target_mocap:
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_MOCAP_BODY)
        mocap_id = model.body_mocapid[mocap_body_id]
        data.mocap_pos[mocap_id] = data.site_xpos[tcp_id]
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, data.site_xmat[tcp_id])
        data.mocap_quat[mocap_id] = quat
        mujoco.mj_forward(model, data)

    return model, data


def build_panda_model(
    cfg: PandaSceneConfig | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile a Panda ``MjSpec`` into ``(MjModel, MjData)`` initialized at ``HOME_QPOS``."""
    cfg = cfg or PandaSceneConfig()
    return _compile_and_init_panda(build_panda_spec(cfg), cfg)


@dataclass
class AssemblySceneConfig(PandaSceneConfig):
    """Configuration for a Franka Panda peg-in-hole assembly scene."""

    add_target_mocap: bool = False
    workpiece: InsertWorkpieceConfig = field(default_factory=rod_insert)
    nominal_socket_pos: tuple[float, float, float] = (0.485, 0.0, 0.0005)
    nominal_socket_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


def build_assembly_spec(cfg: AssemblySceneConfig | None = None) -> mujoco.MjSpec:
    """Build a Franka Panda ``MjSpec`` with welded peg and mocap socket attached.

    Arm link collisions remain disabled when ``disable_arm_collisions=True`` so
    only intended workpiece/socket contacts occur for speed and stability.
    """
    cfg = cfg or AssemblySceneConfig()
    spec = build_panda_spec(cfg)
    flange_body = "hand" if cfg.hand else "attachment"
    cfg.workpiece.attach_welded_peg(spec, tcp_offset=TCP_OFFSET, flange_body=flange_body)
    cfg.workpiece.attach_socket_mocap(
        spec,
        nominal_pos=cfg.nominal_socket_pos,
        nominal_quat=cfg.nominal_socket_quat,
    )
    return spec


def build_assembly_model(
    cfg: AssemblySceneConfig | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile an assembly ``MjSpec`` into ``(MjModel, MjData)`` initialized at ``HOME_QPOS``."""
    cfg = cfg or AssemblySceneConfig()
    return _compile_and_init_panda(build_assembly_spec(cfg), cfg)
