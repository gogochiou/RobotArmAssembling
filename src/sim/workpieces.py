"""Parametric peg-in-hole workpieces backed by ``JeanElsner/mjfit``.

Generates exact convex-decomposed peg and socket collision meshes (with optional
45-degree tip/mouth chamfers) and attaches them to a ``mujoco.MjSpec``:
- Welded peg + flange adapter mounted under the robot's flange body (inheriting
  ``gravcomp``), exposing a ``tip`` site whose ``+z`` points up toward the flange.
- Kinematic mocap socket (pedestal + convex-decomposed hole block + floor) added
  to ``worldbody`` as ``body name="socket"``, exposing a ``mouth`` site whose
  ``+z`` points up out of the hole. Using a mocap socket lets ``AssemblyEnv.reset``
  apply random ``(dx, dy, dyaw)`` offsets instantaneously without recompiling.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

import mjfit
import mujoco
import numpy as np

# Contact & solver parameters matching JeanElsner/mjlab_assembly.
SOLREF: tuple[float, float] = (0.005, 1.0)
SOLIMP: tuple[float, float, float, float, float] = (0.95, 0.99, 0.0005, 0.5, 2.0)
DEFAULT_FRICTION: float = 0.75
TORSIONAL_FRICTION: float = 0.005
ROLLING_FRICTION: float = 0.0001

# Collision bitmasks (contype, conaffinity):
# - Robot / adapter (1, 1) collides with socket (2, 3), never with welded peg (2, 2).
# - Welded peg (2, 2) collides only with socket (2, 3).
ROBOT_BITS: tuple[int, int] = (1, 1)
PEG_BITS_WELDED: tuple[int, int] = (2, 2)
SOCKET_BITS: tuple[int, int] = (2, 3)
FIXTURE_BITS: tuple[int, int] = (1, 3)

TIP_SITE: str = "tip"
MOUTH_SITE: str = "mouth"
SOCKET_BODY: str = "socket"
PEG_BODY: str = "peg"
ADAPTER_BODY: str = "adapter"
FIXTURE_BACKING_GEOM: str = "wp_fixture_backing"
FIXTURE_PILLAR_GEOM: str = "wp_fixture_pillar"

_CURVED_SHAPES = frozenset({"circle", "stadium", "bezier"})
_IDENTITY_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
_FIXTURE_STAND_CLEARANCE: float = 0.015  # [m] behind socket_base (>= 12 mm safety gap)
_FIXTURE_BACKING_THICKNESS: float = 0.020  # [m]
_FIXTURE_ELEVATION_THRESHOLD: float = 0.05  # [m] auto-enable stand when elevated above floor


def _quat_to_mat(quat: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Normalize a ``(w, x, y, z)`` quaternion and convert it to a ``(3, 3)`` rotation matrix."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError(f"Quaternion must be non-zero, got {quat}.")
    q = q / n
    rot_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot_flat, q)
    return rot_flat.reshape(3, 3)


def socket_origin_from_mouth(
    mouth_pos: tuple[float, float, float] | np.ndarray,
    socket_quat: tuple[float, float, float, float] | np.ndarray,
    socket_height: float,
) -> np.ndarray:
    """Compute ``socket_body`` base origin from desired ``mouth`` pose and ``socket_height``.

    Returns ``p_mouth - R_socket @ [0, 0, socket_height]`` so rotating a socket
    around its hole mouth keeps the mouth center fixed in world coordinates.
    """
    mouth = np.asarray(mouth_pos, dtype=np.float64).reshape(3)
    R_socket = _quat_to_mat(socket_quat)
    return mouth - R_socket @ np.array([0.0, 0.0, float(socket_height)], dtype=np.float64)


@dataclass
class _MeshGeomSpec:
    name: str
    mesh_name: str
    vertices: np.ndarray  # flat float64 vertex array (3 * n_verts,)
    rgba: tuple[float, float, float, float]
    mass: float | None
    density: float


def _parse_rgba(text: str | None, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if not text:
        return default
    vals = [float(x) for x in text.split()]
    if len(vals) == 4:
        return (vals[0], vals[1], vals[2], vals[3])
    return default


@dataclass
class InsertWorkpieceConfig:
    """Parametric peg-in-hole workpiece specification."""

    hole: dict[str, Any]
    clearance: float = 0.000507
    peg_length: float = 0.050
    hole_depth: float = 0.025
    hole_floor: float = 0.005
    peg_chamfer: float = 0.0005
    hole_chamfer: float = 0.001
    socket_size: float = 0.050
    socket_height: float = 0.060
    grip_depth: float = 0.015
    peg_mass: float = 0.020
    friction: float = DEFAULT_FRICTION
    symmetry: int = 0  # 0 = continuous (circle), 2 = 180 deg (rect), 1 = asymmetric
    socket_yaw_range: float = 0.0
    max_error: float = 5e-5
    name: str = "insert_workpiece"
    _geom_cache_key: tuple[Any, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _geom_cache: tuple[list[_MeshGeomSpec], list[_MeshGeomSpec]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.clearance <= 0.0:
            raise ValueError(f"clearance must be positive, got {self.clearance}")
        if self.hole_depth <= 0.0:
            raise ValueError(f"hole_depth must be positive, got {self.hole_depth}")
        if self.hole_floor < 0.0:
            raise ValueError(f"hole_floor must be non-negative, got {self.hole_floor}")
        if self.peg_chamfer < 0.0:
            raise ValueError(f"peg_chamfer must be non-negative, got {self.peg_chamfer}")
        if self.hole_chamfer < 0.0:
            raise ValueError(f"hole_chamfer must be non-negative, got {self.hole_chamfer}")
        if self.friction < 0.0:
            raise ValueError(f"friction must be non-negative, got {self.friction}")
        if self.peg_length <= self.grip_depth:
            raise ValueError(
                f"peg_length ({self.peg_length}) must exceed grip_depth ({self.grip_depth})"
            )
        if self.exposed_length <= self.hole_depth:
            raise ValueError(
                f"Exposed peg length ({self.exposed_length:.4f} m) must exceed "
                f"hole_depth ({self.hole_depth:.4f} m) so the adapter clears the socket."
            )
        min_socket_h = self.hole_depth + self.hole_floor
        if self.socket_height < min_socket_h - 1e-9:
            raise ValueError(
                f"socket_height ({self.socket_height}) must be >= hole_depth + hole_floor "
                f"({min_socket_h})."
            )

    @property
    def exposed_length(self) -> float:
        """Length of the peg protruding below the TCP/grip plane [m]."""
        return float(self.peg_length - self.grip_depth)

    @property
    def friction_triple(self) -> tuple[float, float, float]:
        """MuJoCo ``(sliding, torsional, rolling)`` friction tuple."""
        return (float(self.friction), TORSIONAL_FRICTION, ROLLING_FRICTION)

    def _resolved_hole_spec(self) -> dict[str, Any]:
        hole_spec = dict(self.hole)
        kind = hole_spec.get("type")
        if kind in _CURVED_SHAPES and "max_error" not in hole_spec:
            # Keep polygonal chord error strictly below clearance to prevent overlap.
            hole_spec["max_error"] = min(float(self.max_error), 0.25 * float(self.clearance))
        return hole_spec

    def _geometry_cache_key(self) -> tuple[Any, ...]:
        hole_json = json.dumps(self._resolved_hole_spec(), sort_keys=True, default=str)
        return (
            hole_json,
            float(self.clearance),
            float(self.peg_length),
            float(self.socket_size),
            float(self.hole_depth),
            float(self.hole_floor),
            float(self.peg_chamfer),
            float(self.hole_chamfer),
            float(self.peg_mass),
            self.friction_triple,
        )

    def _extract_mjfit_geoms(self) -> tuple[list[_MeshGeomSpec], list[_MeshGeomSpec]]:
        """Invoke ``mjfit.peg`` once (cached per geometry parameters) and parse convex mesh geoms."""
        key = self._geometry_cache_key()
        if self._geom_cache is not None and self._geom_cache_key == key:
            return self._geom_cache

        xml_str = mjfit.peg(
            hole=self._resolved_hole_spec(),
            clearance=self.clearance,
            peg_length=self.peg_length,
            plate_size=self.socket_size,
            plate_thickness=self.hole_depth,
            bottom_thickness=self.hole_floor,
            peg_chamfer=self.peg_chamfer,
            hole_chamfer=self.hole_chamfer,
            peg_mass=self.peg_mass,
            friction=self.friction_triple,
            condim=4,
            center=False,
            standalone=False,
        )
        root = ET.fromstring(xml_str)

        meshes: dict[str, np.ndarray] = {}
        for m in root.findall(".//asset/mesh"):
            if "name" not in m.attrib or "vertex" not in m.attrib:
                continue
            mname = m.attrib["name"]
            verts = np.fromstring(m.attrib["vertex"], sep=" ", dtype=np.float64)
            meshes[mname] = verts

        def parse_body(body_name: str, default_rgba: tuple[float, float, float, float]) -> list[_MeshGeomSpec]:
            body_el = root.find(f".//worldbody/body[@name='{body_name}']")
            if body_el is None:
                raise RuntimeError(f"mjfit XML missing expected body {body_name!r}")
            specs: list[_MeshGeomSpec] = []
            for g in body_el.findall("geom"):
                if "mesh" not in g.attrib or g.attrib.get("class") == "mjfit_visual":
                    continue
                mname = g.attrib["mesh"]
                if mname not in meshes:
                    continue
                gname = g.attrib.get("name", mname)
                rgba = _parse_rgba(g.attrib.get("rgba"), default_rgba)
                mass = float(g.attrib["mass"]) if "mass" in g.attrib else None
                density = float(g.attrib.get("density", 1000.0))
                specs.append(
                    _MeshGeomSpec(
                        name=gname,
                        mesh_name=mname,
                        vertices=meshes[mname],
                        rgba=rgba,
                        mass=mass,
                        density=density,
                    )
                )
            return specs

        peg_geoms = parse_body("peg", (0.90, 0.30, 0.30, 1.0))
        plate_geoms = parse_body("plate", (0.70, 0.75, 0.82, 1.0))
        self._geom_cache_key = key
        self._geom_cache = (peg_geoms, plate_geoms)
        return self._geom_cache

    def attach_welded_peg(
        self,
        spec: mujoco.MjSpec,
        tcp_offset: float = 0.1034,
        flange_body: str = "attachment",
    ) -> None:
        """Mount rigid adapter + welded peg body under ``flange_body``, inheriting ``gravcomp``.

        Adds the ``tip`` site at the bottom center of the peg with its ``+z`` axis
        pointing upward toward the flange (aligned with world ``+z`` at ``HOME_QPOS``).
        """
        flange = spec.body(flange_body)
        if flange is None:
            raise ValueError(f"Flange body {flange_body!r} not found in MjSpec.")
        gravcomp = float(flange.gravcomp)

        peg_geoms, _ = self._extract_mjfit_geoms()

        # Compute adaptive adapter radii from the peg's XY circumradius.
        peg_outer_r = 0.0
        for g in peg_geoms:
            pts = g.vertices.reshape(-1, 3)
            if pts.size > 0:
                peg_outer_r = max(peg_outer_r, float(np.max(np.hypot(pts[:, 0], pts[:, 1]))))
        collet_r = max(0.011, peg_outer_r + 0.005)
        shaft_r = max(0.016, collet_r + 0.004)

        # Rigid mounting adapter spanning flange (z=0) down to TCP (z=tcp_offset).
        adapter = flange.add_body(
            name=ADAPTER_BODY,
            pos=[0.0, 0.0, 0.0],
            gravcomp=gravcomp,
        )
        shaft_len = max(0.005, float(tcp_offset) - float(self.grip_depth))
        adapter.add_geom(
            name="adapter_shaft",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.5 * shaft_len],
            size=[shaft_r, 0.5 * shaft_len, 0.0],
            mass=0.03,
            rgba=[0.22, 0.25, 0.30, 1.0],
            contype=ROBOT_BITS[0],
            conaffinity=ROBOT_BITS[1],
            condim=4,
            friction=list(self.friction_triple),
            solref=list(SOLREF),
            solimp=list(SOLIMP),
        )
        if self.grip_depth > 1e-6:
            adapter.add_geom(
                name="adapter_collet",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, 0.0, shaft_len + 0.5 * self.grip_depth],
                size=[collet_r, 0.5 * self.grip_depth, 0.0],
                mass=0.02,
                rgba=[0.32, 0.36, 0.42, 1.0],
                contype=ROBOT_BITS[0],
                conaffinity=ROBOT_BITS[1],
                condim=4,
                friction=list(self.friction_triple),
                solref=list(SOLREF),
                solimp=list(SOLIMP),
            )

        # Peg body: rotated 180 deg around Y relative to flange so at HOME_QPOS
        # (where R_flange = diag(-1, 1, -1)) the peg frame is world-aligned (R_peg = I),
        # with tip at z = -peg_length/2 (pointing down) and +z pointing up to flange.
        peg_center_z_in_flange = float(tcp_offset) - float(self.grip_depth) + 0.5 * float(self.peg_length)
        peg_body = flange.add_body(
            name=PEG_BODY,
            pos=[0.0, 0.0, peg_center_z_in_flange],
            quat=[0.0, 0.0, 1.0, 0.0],
            gravcomp=gravcomp,
        )

        for g in peg_geoms:
            mesh_name = f"wp_{g.mesh_name}"
            spec.add_mesh(name=mesh_name, uservert=g.vertices)
            geom_kwargs: dict[str, Any] = dict(
                name=f"wp_{g.name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                rgba=list(g.rgba),
                contype=PEG_BITS_WELDED[0],
                conaffinity=PEG_BITS_WELDED[1],
                condim=4,
                friction=list(self.friction_triple),
                solref=list(SOLREF),
                solimp=list(SOLIMP),
            )
            if g.mass is not None:
                geom_kwargs["mass"] = g.mass
            else:
                geom_kwargs["density"] = g.density
            peg_body.add_geom(**geom_kwargs)

        # Tip site at bottom of peg; +z points upward from tip toward flange.
        peg_body.add_site(
            name=TIP_SITE,
            pos=[0.0, 0.0, -0.5 * float(self.peg_length)],
            size=[0.003, 0.003, 0.003],
            rgba=[0.95, 0.75, 0.10, 0.9],
        )

    def attach_socket_mocap(
        self,
        spec: mujoco.MjSpec,
        nominal_pos: tuple[float, float, float] | np.ndarray = (0.485, 0.0, 0.0005),
        nominal_quat: tuple[float, float, float, float] | np.ndarray = _IDENTITY_QUAT,
        add_fixture_stand: bool | None = None,
    ) -> None:
        """Attach the socket as a mocap body ``"socket"`` under ``worldbody``.

        Includes a pedestal raising the hole mouth to ``socket_height`` above
        ``nominal_pos[2]`` for vertical near-floor setups (legacy Phase 2 layout),
        convex-decomposed hole walls + floor from ``mjfit``, and the ``mouth`` site
        at the top center of the hole (local ``+z`` pointing outward).

        For non-vertical or elevated sockets (or when ``add_fixture_stand=True``),
        a static fixture support stand is attached directly to ``worldbody``
        behind the socket base with >= 12 mm clearance so 6-DoF socket
        perturbations never collide with the stand.
        """
        _, plate_geoms = self._extract_mjfit_geoms()
        pos_arr = np.asarray(nominal_pos, dtype=np.float64).reshape(3)
        pos_list = [float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2])]

        quat_arr = np.asarray(nominal_quat, dtype=np.float64).reshape(4)
        quat_norm = float(np.linalg.norm(quat_arr))
        if quat_norm < 1e-12:
            raise ValueError(f"nominal_quat must be non-zero, got {nominal_quat}.")
        quat_arr = quat_arr / quat_norm
        quat_list = [float(quat_arr[0]), float(quat_arr[1]), float(quat_arr[2]), float(quat_arr[3])]

        R_socket = _quat_to_mat(quat_arr)
        z_axis = R_socket[:, 2]
        is_vertical = bool(float(np.dot(z_axis, np.array([0.0, 0.0, 1.0]))) > 1.0 - 1e-6)
        is_near_floor = bool(pos_arr[2] <= _FIXTURE_ELEVATION_THRESHOLD)

        if add_fixture_stand is None:
            use_fixture_stand = (not is_vertical) or (not is_near_floor)
        else:
            use_fixture_stand = bool(add_fixture_stand)

        socket_body = spec.worldbody.add_body(
            name=SOCKET_BODY,
            mocap=True,
            pos=pos_list,
            quat=quat_list,
        )

        pedestal_height = float(self.socket_height) - (float(self.hole_depth) + float(self.hole_floor))
        if is_vertical and is_near_floor and pedestal_height > 1e-6:
            half_xy = 0.5 * float(self.socket_size)
            socket_body.add_geom(
                name="wp_socket_pedestal",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.5 * pedestal_height],
                size=[half_xy, half_xy, 0.5 * pedestal_height],
                rgba=[0.35, 0.39, 0.46, 1.0],
                contype=SOCKET_BITS[0],
                conaffinity=SOCKET_BITS[1],
                condim=4,
                friction=list(self.friction_triple),
                solref=list(SOLREF),
                solimp=list(SOLIMP),
            )

        # Static fixture support stand on worldbody (decoupled from mocap socket body).
        if use_fixture_stand:
            backing_half_xy = 0.5 * float(self.socket_size) + 0.015
            backing_half_z = 0.5 * _FIXTURE_BACKING_THICKNESS
            backing_center = pos_arr - (_FIXTURE_STAND_CLEARANCE + backing_half_z) * z_axis
            spec.worldbody.add_geom(
                name=FIXTURE_BACKING_GEOM,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[float(backing_center[0]), float(backing_center[1]), float(backing_center[2])],
                quat=quat_list,
                size=[backing_half_xy, backing_half_xy, backing_half_z],
                rgba=[0.30, 0.34, 0.40, 1.0],
                contype=FIXTURE_BITS[0],
                conaffinity=FIXTURE_BITS[1],
                condim=4,
                friction=list(self.friction_triple),
                solref=list(SOLREF),
                solimp=list(SOLIMP),
            )
            # Vertical azimuth-symmetric pillar from floor (z=0) up to the backing plate.
            pillar_half_x = backing_half_z
            pillar_half_y = backing_half_z
            # Estimate lowest safe z meeting the backing plate without poking out the front face.
            if abs(float(z_axis[2])) < 0.2:
                pillar_top_z = float(backing_center[2]) - backing_half_xy
            else:
                pillar_top_z = float(backing_center[2]) - 0.5 * backing_half_z
            if pillar_top_z > 0.005:
                spec.worldbody.add_geom(
                    name=FIXTURE_PILLAR_GEOM,
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[float(backing_center[0]), float(backing_center[1]), 0.5 * pillar_top_z],
                    size=[pillar_half_x, pillar_half_y, 0.5 * pillar_top_z],
                    rgba=[0.26, 0.30, 0.36, 1.0],
                    contype=FIXTURE_BITS[0],
                    conaffinity=FIXTURE_BITS[1],
                    condim=4,
                    friction=list(self.friction_triple),
                    solref=list(SOLREF),
                    solimp=list(SOLIMP),
                )

        # Plate body center in socket frame: mjfit plate spans [-hole_depth/2 - hole_floor, +hole_depth/2].
        plate_center_z = max(0.0, pedestal_height) + float(self.hole_floor) + 0.5 * float(self.hole_depth)
        plate_body = socket_body.add_body(
            name="socket_plate",
            pos=[0.0, 0.0, plate_center_z],
        )

        for g in plate_geoms:
            mesh_name = f"wp_{g.mesh_name}"
            spec.add_mesh(name=mesh_name, uservert=g.vertices)
            plate_body.add_geom(
                name=f"wp_{g.name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                rgba=list(g.rgba),
                density=g.density,
                contype=SOCKET_BITS[0],
                conaffinity=SOCKET_BITS[1],
                condim=4,
                friction=list(self.friction_triple),
                solref=list(SOLREF),
                solimp=list(SOLIMP),
            )

        # Mouth site at the top center of the hole; local +z points outward from the hole.
        socket_body.add_site(
            name=MOUTH_SITE,
            pos=[0.0, 0.0, float(self.socket_height)],
            size=[0.003, 0.003, 0.003],
            rgba=[0.15, 0.80, 0.45, 0.9],
        )


def rod_insert(
    peg_diameter: float = 0.007986,
    clearance: float = 0.000507,
    peg_length: float = 0.050,
    hole_depth: float = 0.025,
    hole_floor: float = 0.005,
    peg_chamfer: float = 0.0005,
    hole_chamfer: float = 0.001,
    socket_size: float = 0.050,
    socket_height: float = 0.060,
    grip_depth: float = 0.015,
    peg_mass: float = 0.020,
    friction: float = DEFAULT_FRICTION,
    socket_yaw_range: float = 0.0,
    max_error: float = 5e-5,
) -> InsertWorkpieceConfig:
    """Default 8 mm cylindrical rod + 9 mm chamfered hole (25 mm depth)."""
    hole_radius = 0.5 * float(peg_diameter) + float(clearance)
    return InsertWorkpieceConfig(
        name="rod_insert",
        hole={"type": "circle", "radius": hole_radius},
        clearance=clearance,
        peg_length=peg_length,
        hole_depth=hole_depth,
        hole_floor=hole_floor,
        peg_chamfer=peg_chamfer,
        hole_chamfer=hole_chamfer,
        socket_size=socket_size,
        socket_height=socket_height,
        grip_depth=grip_depth,
        peg_mass=peg_mass,
        friction=friction,
        symmetry=0,
        socket_yaw_range=socket_yaw_range,
        max_error=max_error,
    )


def peg_insert_rect(
    width: float = 0.012,
    height: float = 0.008,
    clearance: float = 0.000507,
    peg_length: float = 0.050,
    hole_depth: float = 0.025,
    hole_floor: float = 0.005,
    peg_chamfer: float = 0.0005,
    hole_chamfer: float = 0.001,
    socket_size: float = 0.050,
    socket_height: float = 0.060,
    grip_depth: float = 0.015,
    peg_mass: float = 0.020,
    friction: float = DEFAULT_FRICTION,
    socket_yaw_range: float = math.radians(30.0),
    max_error: float = 5e-5,
) -> InsertWorkpieceConfig:
    """Default 12x8 mm rectangular peg-in-hole with 180-deg symmetry."""
    return InsertWorkpieceConfig(
        name="peg_insert_rect",
        hole={
            "type": "rect",
            "width": float(width) + 2.0 * float(clearance),
            "height": float(height) + 2.0 * float(clearance),
        },
        clearance=clearance,
        peg_length=peg_length,
        hole_depth=hole_depth,
        hole_floor=hole_floor,
        peg_chamfer=peg_chamfer,
        hole_chamfer=hole_chamfer,
        socket_size=socket_size,
        socket_height=socket_height,
        grip_depth=grip_depth,
        peg_mass=peg_mass,
        friction=friction,
        symmetry=2,
        socket_yaw_range=socket_yaw_range,
        max_error=max_error,
    )
