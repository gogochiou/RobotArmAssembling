"""Extensible multi-algorithm benchmark runner and difficulty-ladder presets.

Designed so adding a new algorithm (e.g., RL, variable impedance, or hybrid
force/moment controller) requires only a single :class:`PolicySpec` entry
without touching any benchmark or plotting code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import mujoco
import numpy as np

from controllers import (
    BaseController,
    DiffIKController,
    TaskImpedanceConfig,
    TaskSpaceImpedanceController,
)
from controllers.math_utils import quat_normalize, quat_rotate_z
from envs import AssemblyEnv
from envs.base_arm_env import Observation
from eval.metrics import (
    EpisodeRecord,
    EpisodeTrace,
    ScenarioSummary,
    compute_summary,
    export_episodes_csv,
    export_summary_csv,
    format_markdown_table,
)
from policies import (
    AdmittanceDockingConfig,
    AdmittanceDockingPolicy,
    BasePolicy,
    ForceDockingBase,
    SpiralSearchConfig,
    SpiralSearchPolicy,
    TiltAndAlignConfig,
    TiltAndAlignPolicy,
)
from policies.docking_common import WrenchSource
from sim import (
    HORIZONTAL_HOME_QPOS,
    HORIZONTAL_SOCKET_POS,
    HORIZONTAL_SOCKET_QUAT,
    TILTED_30_HOME_QPOS,
    TILTED_30_SOCKET_POS,
    TILTED_30_SOCKET_QUAT,
    AssemblySceneConfig,
    InsertWorkpieceConfig,
    SensorNoiseConfig,
    peg_insert_rect,
    rod_insert,
)

__all__ = [
    "BenchmarkReport",
    "BenchmarkRunner",
    "ControllerSpec",
    "DEFAULT_CONTROLLERS",
    "DEFAULT_POLICIES",
    "PolicySpec",
    "QUICK_SCENARIO_NAMES",
    "ScenarioConfig",
    "generate_offsets",
    "make_6dof_ladder",
    "make_difficulty_ladder",
    "make_rl_policy_spec",
    "resolve_scenarios",
    "select_representative_episode",
]


@dataclass(frozen=True)
class PolicySpec:
    """Pluggable policy factory registration entry."""

    name: str
    label: str
    factory: Callable[[InsertWorkpieceConfig, WrenchSource], BasePolicy]


@dataclass(frozen=True)
class ControllerSpec:
    """Pluggable low-level controller factory registration entry."""

    name: str
    label: str
    factory: Callable[[], BaseController]


@dataclass
class ScenarioConfig:
    """Complete specification of one benchmark difficulty scenario."""

    name: str
    description: str
    workpiece: InsertWorkpieceConfig
    offset_xy_range: float = 0.005  # [m] uniform [-r, +r] per axis
    offset_yaw_range: float = 0.0  # [rad] uniform [-r, +r]
    noise_cfg: SensorNoiseConfig | None = None
    wrench_source: WrenchSource = "ft"
    max_duration_s: float = 55.0
    success_depth_ratio: float = 0.95
    success_lateral_margin: float = 0.0005
    nominal_socket_pos: tuple[float, float, float] | None = None
    nominal_socket_quat: tuple[float, float, float, float] | None = None
    initial_qpos: tuple[float, ...] | None = None
    disable_arm_collisions: bool = True
    offset_z_range: float = 0.0  # [m] uniform [-r, +r] axial perturbation along w
    offset_tilt_range: float = 0.0  # [rad] uniform [-r, +r] per roll/pitch axis


def _make_spiral_policy(
    workpiece: InsertWorkpieceConfig, wrench_source: WrenchSource
) -> BasePolicy:
    return SpiralSearchPolicy(
        SpiralSearchConfig(
            peg_exposed_length=workpiece.exposed_length,
            hole_depth=workpiece.hole_depth,
            wrench_source=wrench_source,
        )
    )


def _make_admittance_policy(
    workpiece: InsertWorkpieceConfig, wrench_source: WrenchSource
) -> BasePolicy:
    return AdmittanceDockingPolicy(
        AdmittanceDockingConfig(
            peg_exposed_length=workpiece.exposed_length,
            hole_depth=workpiece.hole_depth,
            wrench_source=wrench_source,
        )
    )


def _make_tilt_align_policy(
    workpiece: InsertWorkpieceConfig, wrench_source: WrenchSource
) -> BasePolicy:
    return TiltAndAlignPolicy(
        TiltAndAlignConfig(
            peg_exposed_length=workpiece.exposed_length,
            hole_depth=workpiece.hole_depth,
            wrench_source=wrench_source,
        )
    )


def _configure_policy_for_scenario(policy: BasePolicy, scenario: ScenarioConfig) -> None:
    """Apply static scenario/workpiece/sensor-mode metadata without leaking ground-truth offsets."""
    cfg_hook = getattr(policy, "configure_for_scenario", None)
    if callable(cfg_hook):
        cfg_hook(scenario)
        return
    if not isinstance(policy, ForceDockingBase):
        return
    wp = scenario.workpiece
    policy.cfg.expected_axial_uncertainty = float(scenario.offset_z_range)
    policy.cfg.workpiece_symmetry = int(wp.symmetry)
    hole = wp.hole
    if hole.get("type") == "circle":
        policy.cfg.peg_radius = max(0.001, float(hole["radius"]) - float(wp.clearance))
    elif hole.get("type") == "rect":
        policy.cfg.peg_radius = max(
            0.001, 0.5 * min(float(hole["width"]), float(hole["height"])) - float(wp.clearance)
        )
    if scenario.noise_cfg is not None and (
        scenario.noise_cfg.payload_mass_error_range > 0.0
        or scenario.noise_cfg.payload_com_error_range > 0.0
    ):
        policy.cfg.tare_mode = "multi_pose_lsq"


def make_rl_policy_spec(
    checkpoint_path: str | Path,
    *,
    force_limit_n: float = 14.0,
    label: str = "RLResidual",
    name: str | None = None,
    device: str = "cpu",
    **policy_cfg_kwargs: object,
) -> PolicySpec:
    """Build a :class:`PolicySpec` for a Phase 6 actor-only checkpoint (lazy torch import)."""
    ckpt = Path(checkpoint_path)
    spec_name = (
        name
        if name is not None
        else label.strip().lower().replace(" ", "_").replace("-", "_")
    )

    def _factory(
        workpiece: InsertWorkpieceConfig,
        wrench_source: WrenchSource,
    ) -> BasePolicy:
        from policies.rl_policy import RLResidualPolicy, RLResidualPolicyConfig

        cfg = RLResidualPolicyConfig(
            checkpoint_path=ckpt,
            device=device,
            force_limit_n=float(force_limit_n),
            wrench_source=wrench_source,
            peg_exposed_length=float(workpiece.exposed_length),
            hole_depth=float(workpiece.hole_depth),
            workpiece_symmetry=int(workpiece.symmetry),
            **policy_cfg_kwargs,  # type: ignore[arg-type]
        )
        return RLResidualPolicy(cfg)

    return PolicySpec(name=spec_name, label=label, factory=_factory)


DEFAULT_POLICIES: dict[str, PolicySpec] = {
    "spiral": PolicySpec(
        name="spiral",
        label="Spiral",
        factory=_make_spiral_policy,
    ),
    "admittance": PolicySpec(
        name="admittance",
        label="Admittance",
        factory=_make_admittance_policy,
    ),
    "tilt_align": PolicySpec(
        name="tilt_align",
        label="TiltAlign",
        factory=_make_tilt_align_policy,
    ),
}

def _make_impedance_se3_controller() -> BaseController:
    return TaskSpaceImpedanceController(
        TaskImpedanceConfig(
            damping_mode="inertia_shaped",
            use_active_rcc=True,
            nullspace="dynamic",
            joint_limit_avoidance_kp=5.0,
        )
    )


DEFAULT_CONTROLLERS: dict[str, ControllerSpec] = {
    "impedance": ControllerSpec(
        name="impedance",
        label="Impedance",
        factory=TaskSpaceImpedanceController,
    ),
    "impedance_se3": ControllerSpec(
        name="impedance_se3",
        label="ImpedanceSE3",
        factory=_make_impedance_se3_controller,
    ),
    "diff_ik": ControllerSpec(
        name="diff_ik",
        label="DiffIK",
        factory=DiffIKController,
    ),
}

QUICK_SCENARIO_NAMES: tuple[str, ...] = (
    "rod_standard",
    "rod_tight_02mm",
    "rod_no_chamfer",
    "rod_noisy_ft",
)


def make_difficulty_ladder() -> list[ScenarioConfig]:
    """Build the 7-stage no-vision peg-in-hole difficulty ladder.

    Covers clearance tightening (0.507 -> 0.20 -> 0.10 mm), chamfer removal,
    realistic F/T noise + bias, Jacobian-estimated wrench channel, and an
    asymmetric 12x8 mm rectangular peg-in-hole geometry.
    """
    realistic_noise = SensorNoiseConfig(
        lpf_alpha=0.35,
        force_noise_std=0.15,
        torque_noise_std=0.002,
        force_bias_range=0.25,
        torque_bias_range=0.004,
    )
    return [
        ScenarioConfig(
            name="rod_standard",
            description="8 mm rod, 0.507 mm clearance, chamfered, ±5 mm XY, ideal F/T",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rod_tight_02mm",
            description="8 mm rod, 0.20 mm tight clearance, chamfered, ±5 mm XY",
            workpiece=rod_insert(clearance=0.00020),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rod_tight_01mm",
            description="8 mm rod, 0.10 mm ultra-tight clearance, chamfered, ±5 mm XY",
            workpiece=rod_insert(clearance=0.00010),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rod_no_chamfer",
            description="8 mm rod, 0.507 mm clearance, NO chamfer (0/0 mm), ±5 mm XY",
            workpiece=rod_insert(clearance=0.000507, peg_chamfer=0.0, hole_chamfer=0.0),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rod_noisy_ft",
            description="8 mm rod, 0.507 mm clearance, chamfered, realistic F/T noise & bias",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=realistic_noise,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rod_jac_wrench",
            description="8 mm rod, 0.507 mm clearance, chamfered, Jacobian wrench channel",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="jac",
        ),
        ScenarioConfig(
            name="rect_peg_aligned",
            description="12x8 mm rect peg (yaw-aligned), 0.507 mm clearance, ±5 mm XY",
            workpiece=peg_insert_rect(clearance=0.000507, socket_yaw_range=0.0),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
        ),
    ]


def make_6dof_ladder() -> list[ScenarioConfig]:
    """Build the 6-scenario Phase 5 SE(3) / 6-DoF spatial assembly benchmark suite."""
    sensor_bias_noise = SensorNoiseConfig(
        lpf_alpha=0.35,
        force_noise_std=0.15,
        torque_noise_std=0.002,
        force_bias_range=0.25,
        torque_bias_range=0.004,
        bias_frame="sensor",
    )
    payload_err_noise = SensorNoiseConfig(
        lpf_alpha=0.35,
        force_noise_std=0.15,
        torque_noise_std=0.002,
        force_bias_range=0.25,
        torque_bias_range=0.004,
        bias_frame="sensor",
        payload_mass_error_range=0.050,
        payload_com_error_range=0.015,
    )
    horiz_q = tuple(float(v) for v in HORIZONTAL_HOME_QPOS)
    tilted_q = tuple(float(v) for v in TILTED_30_HOME_QPOS)

    return [
        ScenarioConfig(
            name="horizontal_rod",
            description="Horizontal -X mouth=(0.55,0,0.55), 8 mm rod, ±5 mm uv, collisions ON",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            noise_cfg=None,
            wrench_source="ft",
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=horiz_q,
            disable_arm_collisions=False,
        ),
        ScenarioConfig(
            name="tilted_30deg_rod",
            description="Tilted 30° mouth=(0.50,0,0.30), 8 mm rod, ±5 mm uv, ±2 mm w",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.005,
            offset_yaw_range=0.0,
            offset_z_range=0.002,
            noise_cfg=None,
            wrench_source="ft",
            nominal_socket_pos=TILTED_30_SOCKET_POS,
            nominal_socket_quat=TILTED_30_SOCKET_QUAT,
            initial_qpos=tilted_q,
            disable_arm_collisions=False,
        ),
        ScenarioConfig(
            name="rod_tilt_3deg",
            description="Vertical 8 mm rod, ±4 mm uv, ±3° roll/pitch tilt",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.004,
            offset_yaw_range=0.0,
            offset_tilt_range=math.radians(3.0),
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="rect_yaw_15deg",
            description="Vertical 12x8 mm rect peg, ±4 mm uv, ±15° yaw",
            workpiece=peg_insert_rect(
                clearance=0.000507, socket_yaw_range=math.radians(15.0)
            ),
            offset_xy_range=0.004,
            offset_yaw_range=math.radians(15.0),
            noise_cfg=None,
            wrench_source="ft",
        ),
        ScenarioConfig(
            name="horizontal_payload_err",
            description="Horizontal 8 mm rod, ±4 mm uv, ±2° tilt, flange bias + ±50g/15mm payload err",
            workpiece=rod_insert(clearance=0.000507),
            offset_xy_range=0.004,
            offset_yaw_range=0.0,
            offset_tilt_range=math.radians(2.0),
            noise_cfg=payload_err_noise,
            wrench_source="ft",
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=horiz_q,
            disable_arm_collisions=False,
        ),
        ScenarioConfig(
            name="horizontal_rect_6dof",
            description="Horizontal 12x8 mm rect, ±3.5 mm uv, ±1.5 mm w, ±2° tilt, ±10° yaw, noisy",
            workpiece=peg_insert_rect(
                clearance=0.000507, socket_yaw_range=math.radians(10.0)
            ),
            offset_xy_range=0.0035,
            offset_yaw_range=math.radians(10.0),
            offset_z_range=0.0015,
            offset_tilt_range=math.radians(2.0),
            noise_cfg=sensor_bias_noise,
            wrench_source="ft",
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=horiz_q,
            disable_arm_collisions=False,
        ),
    ]


def resolve_scenarios(selector: str) -> list[ScenarioConfig]:
    """Resolve ``"ladder"``, ``"quick"``, ``"6dof"``, ``"all"``, or comma-separated names."""
    ladder = make_difficulty_ladder()
    ladder_6dof = make_6dof_ladder()
    all_scenarios = [*ladder, *ladder_6dof]
    by_name = {sc.name: sc for sc in all_scenarios}
    key = selector.strip().lower()
    if key == "ladder":
        return ladder
    if key == "quick":
        return [by_name[name] for name in QUICK_SCENARIO_NAMES]
    if key == "6dof":
        return ladder_6dof
    if key == "all":
        return all_scenarios

    names = [part.strip() for part in selector.split(",") if part.strip()]
    if not names:
        raise ValueError("Scenario selector must not be empty.")
    missing = [n for n in names if n not in by_name]
    if missing:
        valid = ", ".join(by_name.keys())
        raise ValueError(f"Unknown scenario(s): {missing}. Valid names: {valid}")
    seen: set[str] = set()
    dups = [n for n in names if (n in seen or seen.add(n))]
    if dups:
        raise ValueError(f"Duplicate scenario name(s) in selector: {sorted(set(dups))}")
    return [by_name[n] for n in names]


def _clone_observation(obs: Observation) -> Observation:
    """Deep-copy all NumPy array fields so policies cannot mutate env-side state."""
    return Observation(
        q=obs.q.copy(),
        dq=obs.dq.copy(),
        tau_measured=obs.tau_measured.copy(),
        tcp_pos=obs.tcp_pos.copy(),
        tcp_quat=obs.tcp_quat.copy(),
        tcp_vel=obs.tcp_vel.copy(),
        wrench_ft=obs.wrench_ft.copy(),
        wrench_jac=obs.wrench_jac.copy(),
        nominal_hole_pos=(
            obs.nominal_hole_pos.copy() if obs.nominal_hole_pos is not None else None
        ),
        nominal_hole_quat=(
            obs.nominal_hole_quat.copy() if obs.nominal_hole_quat is not None else None
        ),
        last_action=obs.last_action,
        time=float(obs.time),
    )


def _validate_unique_nonempty(items: Sequence[object], kind: str) -> None:
    if not items:
        raise ValueError(f"{kind} must not be empty.")
    seen: set[str] = set()
    dups: list[str] = []
    for item in items:
        name = str(getattr(item, "name"))
        if name in seen:
            dups.append(name)
        seen.add(name)
    if dups:
        raise ValueError(f"Duplicate {kind} name(s): {sorted(set(dups))}")


def generate_offsets(
    scenario: ScenarioConfig,
    num_episodes: int,
    seed: int,
) -> list[tuple[float, ...]]:
    """Deterministically sample identical 3-tuple or 6-tuple offsets for a scenario.

    Returns 3-tuples ``(dx, dy, dyaw)`` when ``offset_z_range == 0`` and
    ``offset_tilt_range == 0`` (preserving Phase 4 compatibility), and 6-tuples
    ``(du, dv, dw, droll, dpitch, dyaw)`` otherwise.
    """
    rng = np.random.default_rng(seed)
    xy_r = float(scenario.offset_xy_range)
    yaw_r = float(scenario.offset_yaw_range)
    z_r = float(scenario.offset_z_range)
    tilt_r = float(scenario.offset_tilt_range)
    is_6dof = z_r > 0.0 or tilt_r > 0.0

    offsets: list[tuple[float, ...]] = []
    for _ in range(int(num_episodes)):
        du = float(rng.uniform(-xy_r, xy_r)) if xy_r > 0.0 else 0.0
        dv = float(rng.uniform(-xy_r, xy_r)) if xy_r > 0.0 else 0.0
        dyaw = float(rng.uniform(-yaw_r, yaw_r)) if yaw_r > 0.0 else 0.0
        if is_6dof:
            dw = float(rng.uniform(-z_r, z_r)) if z_r > 0.0 else 0.0
            droll = float(rng.uniform(-tilt_r, tilt_r)) if tilt_r > 0.0 else 0.0
            dpitch = float(rng.uniform(-tilt_r, tilt_r)) if tilt_r > 0.0 else 0.0
            offsets.append((du, dv, dw, droll, dpitch, dyaw))
        else:
            offsets.append((du, dv, dyaw))
    return offsets


def select_representative_episode(
    offsets: Sequence[tuple[float, ...]],
    target_radius_mm: float = 3.5,
) -> int:
    """Pick the episode index with tangent-plane radial offset closest to ``target_radius_mm``."""
    if not offsets:
        return 0
    radii_mm = [math.hypot(float(off[0]), float(off[1])) * 1000.0 for off in offsets]
    in_band = [i for i, r in enumerate(radii_mm) if 3.0 <= r <= 4.0]
    candidates = in_band if in_band else list(range(len(radii_mm)))
    return min(candidates, key=lambda i: abs(radii_mm[i] - target_radius_mm))


@dataclass
class BenchmarkReport:
    """Complete structured output of a :class:`BenchmarkRunner` run."""

    summaries: list[ScenarioSummary]
    episodes: list[EpisodeRecord]
    traces: dict[tuple[str, str, str], EpisodeTrace]
    scenarios: list[ScenarioConfig]
    trace_offsets_mm: dict[str, tuple[float, ...]] = field(default_factory=dict)
    trace_episode_indices: dict[str, int] = field(default_factory=dict)
    policy_labels: dict[str, str] = field(default_factory=dict)
    controller_labels: dict[str, str] = field(default_factory=dict)

    def combo_label(self, policy_name: str, controller_name: str) -> str:
        p_lbl = self.policy_labels.get(policy_name, policy_name)
        c_lbl = self.controller_labels.get(controller_name, controller_name)
        return f"{p_lbl} · {c_lbl}"

    def traces_for_scenario(self, scenario_name: str) -> dict[str, EpisodeTrace]:
        """Return ``{combo_label: EpisodeTrace}`` for all combos recorded in ``scenario_name``."""
        out: dict[str, EpisodeTrace] = {}
        for (sc_name, p_name, c_name), trace in self.traces.items():
            if sc_name == scenario_name:
                out[self.combo_label(p_name, c_name)] = trace
        return out

    def get_scenario(self, scenario_name: str) -> ScenarioConfig:
        for sc in self.scenarios:
            if sc.name == scenario_name:
                return sc
        raise KeyError(f"Scenario {scenario_name!r} not found in report.")

    def save_csvs(self, out_dir: Path) -> tuple[Path, Path]:
        """Export ``episodes.csv`` and ``summary.csv`` into ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ep_path = export_episodes_csv(self.episodes, out / "episodes.csv")
        sum_path = export_summary_csv(self.summaries, out / "summary.csv")
        return ep_path, sum_path

    def save_markdown(
        self,
        out_path: Path,
        *,
        title: str = "Phase 4 No-Vision Assembly Benchmark Report",
        image_paths: Sequence[Path] = (),
        seed: int | None = None,
    ) -> Path:
        """Export a self-contained Markdown report with summary table and figure links."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_eps = self.summaries[0].num_episodes if self.summaries else 0

        lines: list[str] = [f"# {title}", ""]
        meta_parts = [
            f"**Scenarios:** {len(self.scenarios)}",
            f"**Episodes / cell:** {n_eps}",
            f"**Total episodes:** {len(self.episodes)}",
        ]
        if seed is not None:
            meta_parts.append(f"**Seed:** `{seed}`")
        lines.append(" · ".join(meta_parts))
        lines.append("")

        lines.append("## Summary Table")
        lines.append("")
        lines.append(format_markdown_table(self.summaries))
        lines.append("")

        if self.scenarios:
            lines.append("## Scenarios")
            lines.append("")
            for sc in self.scenarios:
                lines.append(f"- **`{sc.name}`**: {sc.description}")
            lines.append("")

        if image_paths:
            lines.append("## Diagnostic Figures")
            lines.append("")
            for img in image_paths:
                img_p = Path(img)
                try:
                    rel = img_p.resolve().relative_to(out.parent.resolve()).as_posix()
                except ValueError:
                    rel = img_p.name
                lines.append(f"### `{img_p.name}`")
                lines.append("")
                lines.append(f"![{img_p.stem}]({rel})")
                lines.append("")

        out.write_text("\n".join(lines), encoding="utf-8")
        return out


class BenchmarkRunner:
    """Runs fair, fixed-seed multi-policy x multi-controller benchmarks."""

    def __init__(
        self,
        policies: Sequence[PolicySpec] | None = None,
        controllers: Sequence[ControllerSpec] | None = None,
        scenarios: Sequence[ScenarioConfig] | None = None,
        num_episodes: int = 6,
        seed: int = 42,
        seated_dwell_steps: int = 10,
        verbose: bool = True,
    ) -> None:
        if num_episodes <= 0:
            raise ValueError(f"num_episodes must be positive, got {num_episodes}")
        self.policies: list[PolicySpec] = (
            list(policies) if policies is not None else list(DEFAULT_POLICIES.values())
        )
        self.controllers: list[ControllerSpec] = (
            list(controllers) if controllers is not None else list(DEFAULT_CONTROLLERS.values())
        )
        self.scenarios: list[ScenarioConfig] = (
            list(scenarios) if scenarios is not None else make_difficulty_ladder()
        )
        _validate_unique_nonempty(self.policies, "policies")
        _validate_unique_nonempty(self.controllers, "controllers")
        _validate_unique_nonempty(self.scenarios, "scenarios")
        self.num_episodes = int(num_episodes)
        self.seed = int(seed)
        self.seated_dwell_steps = max(1, int(seated_dwell_steps))
        self.verbose = bool(verbose)

    def register_policy(self, spec: PolicySpec) -> None:
        """Append or replace a :class:`PolicySpec` by name."""
        self.policies = [p for p in self.policies if p.name != spec.name] + [spec]

    def register_controller(self, spec: ControllerSpec) -> None:
        """Append or replace a :class:`ControllerSpec` by name."""
        self.controllers = [c for c in self.controllers if c.name != spec.name] + [spec]

    def _run_episode(
        self,
        env: AssemblyEnv,
        policy: BasePolicy,
        scenario: ScenarioConfig,
        policy_spec: PolicySpec,
        ctrl_spec: ControllerSpec,
        episode_idx: int,
        episode_seed: int,
        offset: tuple[float, ...],
        record_trace: bool,
    ) -> tuple[EpisodeRecord, EpisodeTrace | None]:
        if len(offset) == 6:
            du, dv, dw, droll, dpitch, dyaw = (float(v) for v in offset)
        elif len(offset) == 3:
            du, dv, dyaw = (float(v) for v in offset)
            dw = droll = dpitch = 0.0
        else:
            raise ValueError(f"offset must have length 3 or 6, got {len(offset)}.")

        obs = env.reset(offset=offset, seed=episode_seed)
        assert obs.nominal_hole_pos is not None
        nominal_pos = obs.nominal_hole_pos.copy()
        nominal_quat = (
            obs.nominal_hole_quat.copy() if obs.nominal_hole_quat is not None else None
        )
        if nominal_quat is not None and float(np.linalg.norm(nominal_quat)) > 1e-12:
            qn = nominal_quat / float(np.linalg.norm(nominal_quat))
            rot_flat = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rot_flat, qn)
            R_T = rot_flat.reshape(3, 3)
        else:
            R_T = np.eye(3, dtype=np.float64)

        # Strict no-vision contract: pass deep-copied Observation objects only.
        policy.reset(_clone_observation(obs))

        max_steps = max(1, int(round(scenario.max_duration_s / env.dt)))
        has_seated_attr = hasattr(policy, "is_seated")

        f_norms_50hz: list[float] = []
        peak_50hz = 0.0
        peak_torque_50hz = 0.0

        times: list[float] = []
        xy_rel_mm: list[np.ndarray] = []
        depths_mm: list[float] = []
        wrench_ft_list: list[np.ndarray] = []
        wrench_jac_list: list[np.ndarray] = []
        wrench_task_list: list[np.ndarray] = []
        step_peak_500hz_list: list[float] = []
        stiffness_list: list[np.ndarray] = []
        track_stiffness = hasattr(policy, "current_stiffness_4d")
        states: list[str] = []

        info = env.get_info()
        seated_hold_steps = 0
        docking_time_s = float(scenario.max_duration_s)
        terminated_early = False
        nan_aborted = False

        for _ in range(max_steps):
            cmd = policy.act(_clone_observation(obs))
            obs, info = env.step(cmd)

            if not (
                np.all(np.isfinite(obs.q))
                and np.all(np.isfinite(obs.wrench_ft))
                and np.all(np.isfinite(obs.wrench_jac))
            ):
                nan_aborted = True
                break

            w = obs.wrench_jac if scenario.wrench_source == "jac" else obs.wrench_ft
            f_norm = float(np.linalg.norm(w[:3]))
            t_norm = float(np.linalg.norm(w[3:]))
            f_norms_50hz.append(f_norm)
            if f_norm > peak_50hz:
                peak_50hz = f_norm
            if t_norm > peak_torque_50hz:
                peak_torque_50hz = t_norm

            state_label = str(getattr(policy, "state", "ACTIVE"))
            if record_trace:
                times.append(float(obs.time))
                # Task-frame tangent coordinates of the peg TIP (u_tip, v_tip); matches world XY when R_T = I and upright.
                tip_pos = obs.tcp_pos + quat_rotate_z(
                    quat_normalize(obs.tcp_quat), scenario.workpiece.exposed_length
                )
                p_rel_T = R_T.T @ (tip_pos - nominal_pos)
                xy_rel_mm.append(p_rel_T[:2] * 1000.0)
                depths_mm.append(float(info["insertion_depth"]) * 1000.0)
                wrench_ft_list.append(obs.wrench_ft.copy())
                wrench_jac_list.append(obs.wrench_jac.copy())
                wrench_task_list.append(
                    np.concatenate([R_T.T @ w[:3], R_T.T @ w[3:]])
                )
                step_peak_500hz_list.append(float(info["step_peak_contact_force"]))
                if track_stiffness:
                    stiffness_list.append(
                        np.asarray(getattr(policy, "current_stiffness_4d"), dtype=np.float64).reshape(4).copy()
                    )
                states.append(state_label)

            ready_for_dwell = (
                bool(info["is_inserted"]) and bool(getattr(policy, "is_seated", False))
                if has_seated_attr
                else bool(info["is_inserted"])
            )
            if ready_for_dwell:
                if seated_hold_steps == 0:
                    docking_time_s = float(obs.time)
                seated_hold_steps += 1
                if seated_hold_steps >= self.seated_dwell_steps:
                    terminated_early = True
                    break
            else:
                seated_hold_steps = 0

        if nan_aborted or not bool(info["is_inserted"]) or seated_hold_steps == 0:
            docking_time_s = float(obs.time)

        rms_50hz = (
            float(np.sqrt(np.mean(np.square(f_norms_50hz)))) if f_norms_50hz else 0.0
        )
        ss_win = min(self.seated_dwell_steps, len(f_norms_50hz))
        steady_50hz = float(np.mean(f_norms_50hz[-ss_win:])) if ss_win > 0 else 0.0

        raw_rl_time = getattr(policy, "rl_dock_time_s", None)
        rl_dock_time_s: float | None = (
            float(raw_rl_time)
            if raw_rl_time is not None and math.isfinite(float(raw_rl_time))
            else None
        )

        record = EpisodeRecord(
            scenario=scenario.name,
            policy=policy_spec.name,
            controller=ctrl_spec.name,
            actuation_mode=str(info["actuation_mode"]),
            wrench_source=scenario.wrench_source,
            episode_idx=episode_idx,
            seed=episode_seed,
            offset_dx_mm=du * 1000.0,
            offset_dy_mm=dv * 1000.0,
            offset_dyaw_deg=float(math.degrees(dyaw)),
            success=False if nan_aborted else bool(info["is_inserted"]),
            timed_out=False if nan_aborted else (not terminated_early),
            docking_time_s=docking_time_s,
            final_depth_mm=float(info["insertion_depth"]) * 1000.0,
            final_lateral_err_mm=float(info["lateral_error"]) * 1000.0,
            final_yaw_err_deg=float(math.degrees(info["yaw_error_rad"])),
            final_state="NAN_ABORT" if nan_aborted else str(getattr(policy, "state", "ACTIVE")),
            peak_force_50hz_n=peak_50hz,
            rms_force_50hz_n=rms_50hz,
            steady_force_50hz_n=steady_50hz,
            peak_force_500hz_n=float(info["episode_peak_contact_force"]),
            peak_torque_50hz_nm=peak_torque_50hz,
            offset_dz_mm=dw * 1000.0,
            offset_droll_deg=float(math.degrees(droll)),
            offset_dpitch_deg=float(math.degrees(dpitch)),
            final_tilt_err_deg=float(math.degrees(info.get("tilt_error_rad", 0.0))),
            illegal_collisions=int(info.get("illegal_collision_count", 0)),
            rl_dock_time_s=rl_dock_time_s,
        )

        trace: EpisodeTrace | None = None
        if record_trace:
            stiffness_arr = (
                np.asarray(stiffness_list, dtype=np.float64).reshape(-1, 4)
                if (track_stiffness and stiffness_list)
                else None
            )
            trace = EpisodeTrace(
                times=np.asarray(times, dtype=np.float64),
                xy_rel_mm=np.asarray(xy_rel_mm, dtype=np.float64).reshape(-1, 2),
                depths_mm=np.asarray(depths_mm, dtype=np.float64),
                wrench_ft=np.asarray(wrench_ft_list, dtype=np.float64).reshape(-1, 6),
                wrench_jac=np.asarray(wrench_jac_list, dtype=np.float64).reshape(-1, 6),
                step_peak_500hz=np.asarray(step_peak_500hz_list, dtype=np.float64),
                states=states,
                nominal_hole_quat=nominal_quat,
                wrench_task=np.asarray(wrench_task_list, dtype=np.float64).reshape(-1, 6),
                stiffness=stiffness_arr,
            )
        return record, trace

    def run(self) -> BenchmarkReport:
        """Execute all configured ``scenarios x policies x controllers`` evaluations."""
        all_episodes: list[EpisodeRecord] = []
        all_summaries: list[ScenarioSummary] = []
        all_traces: dict[tuple[str, str, str], EpisodeTrace] = {}
        trace_offsets_mm: dict[str, tuple[float, ...]] = {}
        trace_episode_indices: dict[str, int] = {}

        policy_labels = {p.name: p.label for p in self.policies}
        controller_labels = {c.name: c.label for c in self.controllers}

        for sc in self.scenarios:
            offsets = generate_offsets(sc, self.num_episodes, seed=self.seed)
            rep_idx = select_representative_episode(offsets)
            rep_off = offsets[rep_idx]
            trace_episode_indices[sc.name] = rep_idx
            if len(rep_off) == 6:
                trace_offsets_mm[sc.name] = (
                    rep_off[0] * 1000.0,
                    rep_off[1] * 1000.0,
                    rep_off[2] * 1000.0,
                    math.degrees(rep_off[3]),
                    math.degrees(rep_off[4]),
                    math.degrees(rep_off[5]),
                )
            else:
                trace_offsets_mm[sc.name] = (
                    rep_off[0] * 1000.0,
                    rep_off[1] * 1000.0,
                    math.degrees(rep_off[2]),
                )

            if self.verbose:
                if len(rep_off) == 6:
                    off_str = (
                        f"({rep_off[0] * 1000.0:+.2f}, {rep_off[1] * 1000.0:+.2f}, "
                        f"{rep_off[2] * 1000.0:+.2f}) mm, "
                        f"({math.degrees(rep_off[3]):+.1f}, {math.degrees(rep_off[4]):+.1f}, "
                        f"{math.degrees(rep_off[5]):+.1f})°"
                    )
                else:
                    off_str = f"({rep_off[0] * 1000.0:+.2f}, {rep_off[1] * 1000.0:+.2f}) mm"
                print(
                    f"\n[{sc.name}] {sc.description} "
                    f"({self.num_episodes} eps, trace=#{rep_idx} at {off_str})"
                )

            # Build one AssemblyEnv per controller per scenario and reuse it across policies.
            envs_by_ctrl: dict[str, AssemblyEnv] = {}
            for c_spec in self.controllers:
                ctrl = c_spec.factory()
                scene_kwargs: dict[str, object] = {
                    "actuation_mode": ctrl.actuation_mode,
                    "workpiece": sc.workpiece,
                    "disable_arm_collisions": sc.disable_arm_collisions,
                    "initial_qpos": sc.initial_qpos,
                }
                if sc.nominal_socket_pos is not None:
                    scene_kwargs["nominal_socket_pos"] = sc.nominal_socket_pos
                if sc.nominal_socket_quat is not None:
                    scene_kwargs["nominal_socket_quat"] = sc.nominal_socket_quat
                scene_cfg = AssemblySceneConfig(**scene_kwargs)  # type: ignore[arg-type]
                envs_by_ctrl[c_spec.name] = AssemblyEnv(
                    controller=ctrl,
                    scene_cfg=scene_cfg,
                    noise_cfg=sc.noise_cfg,
                    offset_xy_range=sc.offset_xy_range,
                    offset_yaw_range=sc.offset_yaw_range,
                    offset_z_range=sc.offset_z_range,
                    offset_tilt_range=sc.offset_tilt_range,
                    success_depth_ratio=sc.success_depth_ratio,
                    success_lateral_margin=sc.success_lateral_margin,
                    seed=self.seed,
                )

            for p_spec in self.policies:
                for c_spec in self.controllers:
                    env = envs_by_ctrl[c_spec.name]
                    policy = p_spec.factory(sc.workpiece, sc.wrench_source)
                    _configure_policy_for_scenario(policy, sc)
                    attach_hook = getattr(policy, "attach_controller", None)
                    if callable(attach_hook):
                        attach_hook(env.controller)
                    cell_records: list[EpisodeRecord] = []

                    for ep_idx, offset in enumerate(offsets):
                        ep_seed = self.seed + ep_idx
                        rec, trace = self._run_episode(
                            env=env,
                            policy=policy,
                            scenario=sc,
                            policy_spec=p_spec,
                            ctrl_spec=c_spec,
                            episode_idx=ep_idx,
                            episode_seed=ep_seed,
                            offset=offset,
                            record_trace=(ep_idx == rep_idx),
                        )
                        cell_records.append(rec)
                        all_episodes.append(rec)
                        if trace is not None:
                            all_traces[(sc.name, p_spec.name, c_spec.name)] = trace

                    summary = compute_summary(
                        cell_records,
                        scenario=sc.name,
                        policy=p_spec.name,
                        controller=c_spec.name,
                        wrench_source=sc.wrench_source,
                    )
                    all_summaries.append(summary)

                    if self.verbose:
                        t_disp = (
                            f"{summary.mean_time_s:.2f}s"
                            if math.isfinite(summary.mean_time_s)
                            else "N/A"
                        )
                        print(
                            f"  {p_spec.label:10s} · {c_spec.label:9s} | "
                            f"succ={summary.num_success:2d}/{summary.num_episodes:<2d} "
                            f"({100.0 * summary.success_rate:3.0f}%) | "
                            f"time={t_disp:>6s} | "
                            f"500Hz pk={summary.mean_peak_500hz_n:5.2f}/{summary.max_peak_500hz_n:5.2f} N"
                        )

        return BenchmarkReport(
            summaries=all_summaries,
            episodes=all_episodes,
            traces=all_traces,
            scenarios=list(self.scenarios),
            trace_offsets_mm=trace_offsets_mm,
            trace_episode_indices=trace_episode_indices,
            policy_labels=policy_labels,
            controller_labels=controller_labels,
        )
