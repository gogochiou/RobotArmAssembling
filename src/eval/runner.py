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

import numpy as np

from controllers import BaseController, DiffIKController, TaskSpaceImpedanceController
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
    SpiralSearchConfig,
    SpiralSearchPolicy,
)
from policies.docking_common import WrenchSource
from sim import (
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
    "make_difficulty_ladder",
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
}

DEFAULT_CONTROLLERS: dict[str, ControllerSpec] = {
    "impedance": ControllerSpec(
        name="impedance",
        label="Impedance",
        factory=TaskSpaceImpedanceController,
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


def resolve_scenarios(selector: str) -> list[ScenarioConfig]:
    """Resolve ``"ladder"``, ``"quick"``, or comma-separated scenario names."""
    ladder = make_difficulty_ladder()
    by_name = {sc.name: sc for sc in ladder}
    key = selector.strip().lower()
    if key == "ladder":
        return ladder
    if key == "quick":
        return [by_name[name] for name in QUICK_SCENARIO_NAMES]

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
) -> list[tuple[float, float, float]]:
    """Deterministically sample identical ``(dx, dy, dyaw)`` offsets for a scenario."""
    rng = np.random.default_rng(seed)
    xy_r = float(scenario.offset_xy_range)
    yaw_r = float(scenario.offset_yaw_range)
    offsets: list[tuple[float, float, float]] = []
    for _ in range(int(num_episodes)):
        dx = float(rng.uniform(-xy_r, xy_r)) if xy_r > 0.0 else 0.0
        dy = float(rng.uniform(-xy_r, xy_r)) if xy_r > 0.0 else 0.0
        dyaw = float(rng.uniform(-yaw_r, yaw_r)) if yaw_r > 0.0 else 0.0
        offsets.append((dx, dy, dyaw))
    return offsets


def select_representative_episode(
    offsets: Sequence[tuple[float, float, float]],
    target_radius_mm: float = 3.5,
) -> int:
    """Pick the episode index with radial XY offset closest to ``target_radius_mm`` (3-4 mm)."""
    if not offsets:
        return 0
    radii_mm = [math.hypot(dx, dy) * 1000.0 for dx, dy, _ in offsets]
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
    trace_offsets_mm: dict[str, tuple[float, float, float]] = field(default_factory=dict)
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
        offset: tuple[float, float, float],
        record_trace: bool,
    ) -> tuple[EpisodeRecord, EpisodeTrace | None]:
        obs = env.reset(offset=offset, seed=episode_seed)
        assert obs.nominal_hole_pos is not None
        nominal_xy = obs.nominal_hole_pos[:2].copy()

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
        step_peak_500hz_list: list[float] = []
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
                xy_rel_mm.append((obs.tcp_pos[:2] - nominal_xy) * 1000.0)
                depths_mm.append(float(info["insertion_depth"]) * 1000.0)
                wrench_ft_list.append(obs.wrench_ft.copy())
                wrench_jac_list.append(obs.wrench_jac.copy())
                step_peak_500hz_list.append(float(info["step_peak_contact_force"]))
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

        record = EpisodeRecord(
            scenario=scenario.name,
            policy=policy_spec.name,
            controller=ctrl_spec.name,
            actuation_mode=str(info["actuation_mode"]),
            wrench_source=scenario.wrench_source,
            episode_idx=episode_idx,
            seed=episode_seed,
            offset_dx_mm=float(offset[0]) * 1000.0,
            offset_dy_mm=float(offset[1]) * 1000.0,
            offset_dyaw_deg=float(math.degrees(offset[2])),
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
        )

        trace: EpisodeTrace | None = None
        if record_trace:
            trace = EpisodeTrace(
                times=np.asarray(times, dtype=np.float64),
                xy_rel_mm=np.asarray(xy_rel_mm, dtype=np.float64).reshape(-1, 2),
                depths_mm=np.asarray(depths_mm, dtype=np.float64),
                wrench_ft=np.asarray(wrench_ft_list, dtype=np.float64).reshape(-1, 6),
                wrench_jac=np.asarray(wrench_jac_list, dtype=np.float64).reshape(-1, 6),
                step_peak_500hz=np.asarray(step_peak_500hz_list, dtype=np.float64),
                states=states,
            )
        return record, trace

    def run(self) -> BenchmarkReport:
        """Execute all configured ``scenarios x policies x controllers`` evaluations."""
        all_episodes: list[EpisodeRecord] = []
        all_summaries: list[ScenarioSummary] = []
        all_traces: dict[tuple[str, str, str], EpisodeTrace] = {}
        trace_offsets_mm: dict[str, tuple[float, float, float]] = {}
        trace_episode_indices: dict[str, int] = {}

        policy_labels = {p.name: p.label for p in self.policies}
        controller_labels = {c.name: c.label for c in self.controllers}

        for sc in self.scenarios:
            offsets = generate_offsets(sc, self.num_episodes, seed=self.seed)
            rep_idx = select_representative_episode(offsets)
            rep_off = offsets[rep_idx]
            trace_episode_indices[sc.name] = rep_idx
            trace_offsets_mm[sc.name] = (
                rep_off[0] * 1000.0,
                rep_off[1] * 1000.0,
                math.degrees(rep_off[2]),
            )

            if self.verbose:
                print(
                    f"\n[{sc.name}] {sc.description} "
                    f"({self.num_episodes} eps, trace=#{rep_idx} at "
                    f"({rep_off[0] * 1000.0:+.2f}, {rep_off[1] * 1000.0:+.2f}) mm)"
                )

            # Build one AssemblyEnv per controller per scenario and reuse it across policies.
            envs_by_ctrl: dict[str, AssemblyEnv] = {}
            for c_spec in self.controllers:
                ctrl = c_spec.factory()
                scene_cfg = AssemblySceneConfig(
                    actuation_mode=ctrl.actuation_mode,
                    workpiece=sc.workpiece,
                )
                envs_by_ctrl[c_spec.name] = AssemblyEnv(
                    controller=ctrl,
                    scene_cfg=scene_cfg,
                    noise_cfg=sc.noise_cfg,
                    offset_xy_range=sc.offset_xy_range,
                    offset_yaw_range=sc.offset_yaw_range,
                    success_depth_ratio=sc.success_depth_ratio,
                    success_lateral_margin=sc.success_lateral_margin,
                    seed=self.seed,
                )

            for p_spec in self.policies:
                for c_spec in self.controllers:
                    env = envs_by_ctrl[c_spec.name]
                    policy = p_spec.factory(sc.workpiece, sc.wrench_source)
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
