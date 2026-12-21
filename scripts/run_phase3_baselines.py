"""Phase 3 benchmark & diagnostic visualization for pure force-feedback docking baselines.

Compares ``SpiralSearchPolicy`` (Archimedean spiral + constant axial preload) vs.
``AdmittanceDockingPolicy`` (lateral force + tip-transported bending moment / CoP
guidance + axial force admittance) across both ``TaskSpaceImpedanceController``
(torque mode) and ``DiffIKController`` (position mode) on identical fixed-seed
random XY hole offsets.

Examples:
    # Default: 20 random +-5 mm episodes across all 4 (policy x controller) pairs
    uv run python scripts/run_phase3_baselines.py

    # Evaluate Jacobian-estimated wrench channel
    uv run python scripts/run_phase3_baselines.py --wrench jac --episodes 10

    # Live MuJoCo 3D viewer demo at (+3.5 mm, -3.0 mm)
    uv run python scripts/run_phase3_baselines.py --viewer --policy admittance --controller diff_ik
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib
import mujoco.viewer
import numpy as np

from controllers import BaseController, DiffIKController, TaskSpaceImpedanceController
from envs import AssemblyEnv
from policies import (
    AdmittanceDockingConfig,
    AdmittanceDockingPolicy,
    BasePolicy,
    SpiralSearchConfig,
    SpiralSearchPolicy,
)
from sim import AssemblySceneConfig, rod_insert

PolicyName = Literal["spiral", "admittance"]
ControllerName = Literal["impedance", "diff_ik"]
WrenchSource = Literal["ft", "jac"]


@dataclass
class EpisodeResult:
    offset_m: tuple[float, float, float]
    success: bool
    docking_time_s: float
    final_depth_mm: float
    final_lateral_err_mm: float
    final_state: str
    peak_force_50hz_n: float
    steady_force_50hz_n: float
    peak_force_500hz_n: float
    # Optional full time-series trace (stored for representative episode plotting).
    times: np.ndarray | None = None
    xy_rel_mm: np.ndarray | None = None
    depths_mm: np.ndarray | None = None
    fz_50hz: np.ndarray | None = None
    step_peak_500hz: np.ndarray | None = None


def make_controller(name: ControllerName) -> BaseController:
    if name == "impedance":
        return TaskSpaceImpedanceController()
    if name == "diff_ik":
        return DiffIKController()
    raise ValueError(f"Unknown controller: {name!r}")


def make_policy(
    name: PolicyName,
    wrench_source: WrenchSource,
    peg_exposed_length: float,
    hole_depth: float,
) -> BasePolicy:
    if name == "spiral":
        return SpiralSearchPolicy(
            SpiralSearchConfig(
                peg_exposed_length=peg_exposed_length,
                hole_depth=hole_depth,
                wrench_source=wrench_source,
            )
        )
    if name == "admittance":
        return AdmittanceDockingPolicy(
            AdmittanceDockingConfig(
                peg_exposed_length=peg_exposed_length,
                hole_depth=hole_depth,
                wrench_source=wrench_source,
            )
        )
    raise ValueError(f"Unknown policy: {name!r}")


def run_episode(
    env: AssemblyEnv,
    policy: BasePolicy,
    offset: tuple[float, float, float],
    max_duration_s: float = 55.0,
    record_trace: bool = False,
    viewer=None,
) -> EpisodeResult:
    """Run a single blind docking episode until seated or timeout."""
    obs = env.reset(offset=offset)
    policy.reset(obs)
    nominal_xy = obs.nominal_hole_pos[:2].copy()

    max_steps = max(1, int(round(max_duration_s / env.dt)))
    wrench_source = getattr(getattr(policy, "cfg", None), "wrench_source", "ft")

    times: list[float] = []
    xy_rel_mm: list[np.ndarray] = []
    depths_mm: list[float] = []
    fz_50hz: list[float] = []
    step_peak_500hz: list[float] = []
    f_norm_50hz_list: list[float] = []

    peak_50 = 0.0
    info = env.get_info()
    seated_hold_steps = 0
    docking_time_s = max_duration_s

    for _ in range(max_steps):
        t_wall = time.perf_counter()
        cmd = policy.act(obs)
        obs, info = env.step(cmd)

        w = obs.wrench_jac if wrench_source == "jac" else obs.wrench_ft
        f_norm = float(np.linalg.norm(w[:3]))
        peak_50 = max(peak_50, f_norm)
        f_norm_50hz_list.append(f_norm)

        if record_trace:
            times.append(float(obs.time))
            xy_rel_mm.append((obs.tcp_pos[:2] - nominal_xy) * 1000.0)
            depths_mm.append(float(info["insertion_depth"]) * 1000.0)
            fz_50hz.append(float(w[2]))
            step_peak_500hz.append(float(info["step_peak_contact_force"]))

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            elapsed = time.perf_counter() - t_wall
            if elapsed < env.dt:
                time.sleep(env.dt - elapsed)

        if info["is_inserted"] and getattr(policy, "is_seated", False):
            if seated_hold_steps == 0:
                docking_time_s = float(obs.time)
            seated_hold_steps += 1
            # Dwell briefly (10 steps = 0.2 s) to measure steady seated contact force.
            if seated_hold_steps >= 10:
                break

    if not info["is_inserted"]:
        docking_time_s = float(obs.time)
    elif seated_hold_steps == 0:
        docking_time_s = float(obs.time)

    ss_win = min(10, len(f_norm_50hz_list))
    steady_force = float(np.mean(f_norm_50hz_list[-ss_win:])) if ss_win > 0 else 0.0

    return EpisodeResult(
        offset_m=offset,
        success=bool(info["is_inserted"]),
        docking_time_s=docking_time_s,
        final_depth_mm=float(info["insertion_depth"]) * 1000.0,
        final_lateral_err_mm=float(info["lateral_error"]) * 1000.0,
        final_state=str(getattr(policy, "state", "UNKNOWN")),
        peak_force_50hz_n=peak_50,
        steady_force_50hz_n=steady_force,
        peak_force_500hz_n=float(info["episode_peak_contact_force"]),
        times=np.asarray(times, dtype=np.float64) if record_trace else None,
        xy_rel_mm=np.asarray(xy_rel_mm, dtype=np.float64) if record_trace else None,
        depths_mm=np.asarray(depths_mm, dtype=np.float64) if record_trace else None,
        fz_50hz=np.asarray(fz_50hz, dtype=np.float64) if record_trace else None,
        step_peak_500hz=np.asarray(step_peak_500hz, dtype=np.float64) if record_trace else None,
    )


def save_comparison_plot(
    summary_results: dict[str, list[EpisodeResult]],
    rep_traces: dict[str, EpisodeResult],
    rep_offset_mm: tuple[float, float],
    hole_radius_mm: float,
    chamfer_outer_radius_mm: float,
    success_depth_mm: float,
    wrench_source: str,
    offset_mm: float,
    out_path: Path,
) -> None:
    """Save clean 4-panel Phase 3 diagnostic & comparison figure."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    palette = {
        "Spiral · Impedance": ("#dc2626", "--"),
        "Spiral · DiffIK": ("#f97316", "-."),
        "Admittance · Impedance": ("#1d4ed8", "-"),
        "Admittance · DiffIK": ("#15803d", "-"),
    }

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): Representative Eccentric XY Search Trajectory
    # ------------------------------------------------------------------
    ax_xy = axes[0, 0]
    ox, oy = rep_offset_mm
    hole_circle = Circle(
        (ox, oy),
        hole_radius_mm,
        facecolor="#dcfce7",
        edgecolor="#15803d",
        linewidth=1.6,
        alpha=0.65,
        label=f"True Hole Mouth (r={hole_radius_mm:.1f} mm)",
        zorder=1,
    )
    chamfer_circle = Circle(
        (ox, oy),
        chamfer_outer_radius_mm,
        facecolor="none",
        edgecolor="#15803d",
        linestyle=":",
        linewidth=1.2,
        label=f"Chamfer Rim (r={chamfer_outer_radius_mm:.1f} mm)",
        zorder=1,
    )
    ax_xy.add_patch(hole_circle)
    ax_xy.add_patch(chamfer_circle)
    ax_xy.plot([0.0], [0.0], marker="x", markersize=8, mew=2.0, color="#0f172a", label="Nominal Hole (0, 0)", zorder=5)
    ax_xy.plot([ox], [oy], marker="+", markersize=9, mew=2.0, color="#15803d", zorder=5)

    for label, ep in rep_traces.items():
        assert ep.xy_rel_mm is not None
        color, ls = palette.get(label, ("#334155", "-"))
        ax_xy.plot(
            ep.xy_rel_mm[:, 0],
            ep.xy_rel_mm[:, 1],
            color=color,
            linestyle=ls,
            linewidth=1.9,
            alpha=0.92,
            label=f"{label} ({ep.docking_time_s:.1f} s)",
            zorder=3,
        )
        ax_xy.plot(
            [ep.xy_rel_mm[-1, 0]],
            [ep.xy_rel_mm[-1, 1]],
            marker="o",
            markersize=4.5,
            color=color,
            zorder=4,
        )

    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("Relative TCP X [mm]")
    ax_xy.set_ylabel("Relative TCP Y [mm]")
    ax_xy.set_title(f"Representative XY Trajectory · Offset = ({ox:+.2f}, {oy:+.2f}) mm")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="best", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): Representative Insertion Depth vs. Time
    # ------------------------------------------------------------------
    ax_dp = axes[0, 1]
    for label, ep in rep_traces.items():
        assert ep.times is not None and ep.depths_mm is not None
        color, ls = palette.get(label, ("#334155", "-"))
        ax_dp.plot(
            ep.times,
            ep.depths_mm,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=label,
        )
    ax_dp.axhline(
        success_depth_mm,
        color="#15803d",
        linestyle=":",
        linewidth=1.4,
        label=f"Success Depth ({success_depth_mm:.2f} mm)",
    )
    ax_dp.set_xlabel("Time [s]")
    ax_dp.set_ylabel("Insertion Depth [mm]")
    ax_dp.set_title("Insertion Depth Trajectory (Representative Eccentric Trial)")
    ax_dp.set_ylim(-1.0, 27.5)
    ax_dp.grid(True, alpha=0.3)
    ax_dp.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Left): Contact Force Fz (50 Hz) & Safety Ceiling
    # ------------------------------------------------------------------
    ax_fz = axes[1, 0]
    for label, ep in rep_traces.items():
        assert ep.times is not None and ep.fz_50hz is not None
        color, ls = palette.get(label, ("#334155", "-"))
        ax_fz.plot(
            ep.times,
            ep.fz_50hz,
            color=color,
            linestyle=ls,
            linewidth=1.7,
            alpha=0.9,
            label=f"{label} (500 Hz pk={ep.peak_force_500hz_n:.1f} N)",
        )
    ax_fz.axhline(
        15.0,
        color="#991b1b",
        linestyle="--",
        linewidth=1.4,
        label="Safety Limit (15.0 N)",
    )
    ax_fz.set_xlabel("Time [s]")
    ax_fz.set_ylabel(f"Axial Contact Force Fz [N] ({wrench_source})")
    ax_fz.set_title("Contact Force Profile (50 Hz Fz + 500 Hz Substep Peak in Legend)")
    ax_fz.set_ylim(-0.5, 16.8)
    ax_fz.grid(True, alpha=0.3)
    ax_fz.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 4 (Bottom-Right): Multi-Combo Success Rate, Mean Time & Peak Force
    # ------------------------------------------------------------------
    ax_bar = axes[1, 1]
    labels = list(summary_results.keys())
    short_labels = [lbl.replace(" · ", "\n") for lbl in labels]
    x = np.arange(len(labels))
    width = 0.26

    succ_rates = []
    mean_times = []
    mean_p500 = []
    max_p500 = []
    for lbl in labels:
        eps = summary_results[lbl]
        succ_eps = [e for e in eps if e.success]
        succ_rates.append(100.0 * len(succ_eps) / max(len(eps), 1))
        mean_times.append(float(np.mean([e.docking_time_s for e in succ_eps])) if succ_eps else 0.0)
        mean_p500.append(float(np.mean([e.peak_force_500hz_n for e in eps])) if eps else 0.0)
        max_p500.append(float(np.max([e.peak_force_500hz_n for e in eps])) if eps else 0.0)

    bars_t = ax_bar.bar(
        x - width / 2,
        mean_times,
        width=width,
        color="#2563eb",
        alpha=0.88,
        label="Mean Docking Time [s]",
    )
    bars_f = ax_bar.bar(
        x + width / 2,
        mean_p500,
        width=width,
        color="#f59e0b",
        alpha=0.88,
        label="Mean 500 Hz Peak [N]",
    )
    ax_bar.scatter(
        x + width / 2,
        max_p500,
        marker="D",
        s=46,
        color="#b91c1c",
        edgecolor="#ffffff",
        linewidth=0.8,
        zorder=5,
        label="Max 500 Hz Peak [N]",
    )
    ax_bar.axhline(15.0, color="#991b1b", linestyle=":", linewidth=1.2, label="Force Ceiling (15 N)")

    for bar, val in zip(bars_t, mean_times, strict=True):
        y_txt = val + 0.9 if abs(val - 15.0) < 1.5 else val + 0.5
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            f"{val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#1e3a8a",
        )
    for bar, mean_v, max_v in zip(bars_f, mean_p500, max_p500, strict=True):
        cx = bar.get_x() + bar.get_width() / 2
        # Mean force inside/just above orange bar; Max force clearly above the red diamond.
        ax_bar.text(
            cx,
            max(1.2, mean_v - 2.2),
            f"{mean_v:.1f}",
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color="#78350f",
        )
        y_max_txt = max_v + 1.0 if abs(max_v - 15.0) < 1.5 else max_v + 0.8
        if 13.0 <= max_v <= 15.2:
            y_max_txt = 15.5
        ax_bar.text(
            cx,
            y_max_txt,
            f"{max_v:.1f}N",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_labels, fontsize=8.8)
    ax_bar.set_ylabel("Time [s]  /  Force [N]")
    ymax = max(
        max(mean_times, default=20.0),
        max(max_p500, default=15.0),
        16.0,
    ) * 1.44
    ax_bar.set_ylim(0.0, ymax)
    ax_bar.grid(True, axis="y", alpha=0.3)

    # Annotate success rate badge cleanly above each group.
    for xi, sr in zip(x, succ_rates, strict=True):
        ax_bar.text(
            xi,
            ymax * 0.94,
            f"Succ: {sr:.0f}%",
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#15803d" if sr >= 90.0 else "#b91c1c",
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="#f0fdf4" if sr >= 90.0 else "#fef2f2",
                ec="#86efac" if sr >= 90.0 else "#fca5a5",
                lw=0.9,
            ),
        )

    n_eps = len(next(iter(summary_results.values())))
    ax_bar.set_title(
        f"Benchmark Summary ({n_eps} Random ±{offset_mm:.1f} mm Trials · wrench={wrench_source})"
    )
    ax_bar.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.5, framealpha=0.94)

    fig.suptitle(
        f"Phase 3 Pure Force-Feedback Auto-Docking Baselines (No Vision · ±{offset_mm:.1f} mm · {wrench_source})",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Phase 3 diagnostic comparison plot to: {out_path}")


def print_comparison_table(summary_results: dict[str, list[EpisodeResult]]) -> None:
    header = (
        f"{'Policy · Controller':24s} | {'Success':11s} | {'Mean Time':9s} | "
        f"{'50Hz Pk (avg/max)':17s} | {'Steady F':8s} | {'500Hz Pk (avg/max)':18s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for label, eps in summary_results.items():
        n = len(eps)
        succ_eps = [e for e in eps if e.success]
        n_succ = len(succ_eps)
        sr = 100.0 * n_succ / max(n, 1)
        mean_t = float(np.mean([e.docking_time_s for e in succ_eps])) if succ_eps else float("nan")
        avg_p50 = float(np.mean([e.peak_force_50hz_n for e in eps]))
        max_p50 = float(np.max([e.peak_force_50hz_n for e in eps]))
        avg_ss = float(np.mean([e.steady_force_50hz_n for e in succ_eps])) if succ_eps else float("nan")
        avg_p500 = float(np.mean([e.peak_force_500hz_n for e in eps]))
        max_p500 = float(np.max([e.peak_force_500hz_n for e in eps]))
        print(
            f"{label:24s} | {n_succ:2d}/{n:<2d} ({sr:3.0f}%) | {mean_t:7.2f} s | "
            f"{avg_p50:6.2f} / {max_p50:6.2f} N | {avg_ss:6.2f} N | "
            f"{avg_p500:6.2f} / {max_p500:6.2f} N"
        )
    print("=" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 pure force-feedback docking baseline benchmark & visualization."
    )
    parser.add_argument(
        "--policy",
        choices=["both", "spiral", "admittance"],
        default="both",
        help="Docking baseline policy to run (default: both).",
    )
    parser.add_argument(
        "--controller",
        choices=["impedance", "diff_ik", "both"],
        default="both",
        help="Low-level controller / actuation mode (default: both).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of fixed-seed random XY offset episodes per combination (default: 20).",
    )
    parser.add_argument(
        "--offset-mm",
        type=float,
        default=5.0,
        help="Uniform XY hole offset half-range in mm (default: 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for generating identical evaluation offsets (default: 42).",
    )
    parser.add_argument(
        "--wrench",
        choices=["ft", "jac"],
        default="ft",
        help="6D wrench sensing channel used by policies (default: ft).",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive MuJoCo 3D viewer for an eccentric (+3.5, -3.0) mm live demo.",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=ROOT / "outputs" / "phase3_baselines.png",
        help="Output path for the diagnostic comparison figure.",
    )
    args = parser.parse_args()

    policies: list[PolicyName] = (
        ["spiral", "admittance"] if args.policy == "both" else [args.policy]
    )
    controllers: list[ControllerName] = (
        ["impedance", "diff_ik"] if args.controller == "both" else [args.controller]
    )

    workpiece = rod_insert()
    hole_radius_mm = float(workpiece.hole["radius"]) * 1000.0
    chamfer_outer_radius_mm = (float(workpiece.hole["radius"]) + workpiece.hole_chamfer) * 1000.0

    # Live MuJoCo 3D viewer demonstration mode.
    if args.viewer:
        demo_policy_name: PolicyName = "admittance" if args.policy == "both" else args.policy
        demo_ctrl_name: ControllerName = "impedance" if args.controller == "both" else args.controller
        demo_offset = (0.0035, -0.0030, 0.0)
        ctrl = make_controller(demo_ctrl_name)
        env = AssemblyEnv(
            controller=ctrl,
            scene_cfg=AssemblySceneConfig(actuation_mode=ctrl.actuation_mode, workpiece=workpiece),
        )
        pol = make_policy(demo_policy_name, args.wrench, workpiece.exposed_length, workpiece.hole_depth)
        print(
            f"Launching live 3D viewer demo: policy={demo_policy_name}, controller={demo_ctrl_name}, "
            f"wrench={args.wrench}, offset=(+3.50, -3.00) mm"
        )
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            res = run_episode(env, pol, offset=demo_offset, record_trace=False, viewer=viewer)
            print(
                f"Demo finished: success={res.success}, time={res.docking_time_s:.2f} s, "
                f"depth={res.final_depth_mm:.2f} mm, peak50={res.peak_force_50hz_n:.2f} N, "
                f"peak500={res.peak_force_500hz_n:.2f} N"
            )
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
        return

    # Fixed-seed random offset suite shared identically across all combinations.
    rng = np.random.default_rng(args.seed)
    half_m = args.offset_mm / 1000.0
    offsets: list[tuple[float, float, float]] = [
        (float(rng.uniform(-half_m, half_m)), float(rng.uniform(-half_m, half_m)), 0.0)
        for _ in range(args.episodes)
    ]

    # Pick a clearly eccentric representative trial (prefer radial offset in [3.2, 4.3] mm) for plotting.
    radii_mm = [float(np.hypot(dx, dy) * 1000.0) for dx, dy, _ in offsets]
    rep_idx = int(np.argmin([abs(r - 3.7) for r in radii_mm]))
    rep_offset = offsets[rep_idx]
    rep_offset_mm = (rep_offset[0] * 1000.0, rep_offset[1] * 1000.0)

    print(
        f"Phase 3 Benchmark: {args.episodes} episodes, offset in ±{args.offset_mm:.1f} mm, "
        f"seed={args.seed}, wrench={args.wrench}"
    )
    print(
        f"Representative trace episode: #{rep_idx} at offset=({rep_offset_mm[0]:+.2f}, {rep_offset_mm[1]:+.2f}) mm "
        f"(r={radii_mm[rep_idx]:.2f} mm)"
    )

    label_map_p = {"spiral": "Spiral", "admittance": "Admittance"}
    label_map_c = {"impedance": "Impedance", "diff_ik": "DiffIK"}

    summary_results: dict[str, list[EpisodeResult]] = {}
    rep_traces: dict[str, EpisodeResult] = {}
    success_depth_mm: float | None = None

    for pname in policies:
        for cname in controllers:
            combo_label = f"{label_map_p[pname]} · {label_map_c[cname]}"
            ctrl = make_controller(cname)
            env = AssemblyEnv(
                controller=ctrl,
                scene_cfg=AssemblySceneConfig(
                    actuation_mode=ctrl.actuation_mode, workpiece=workpiece
                ),
                offset_xy_range=half_m,
            )
            if success_depth_mm is None:
                success_depth_mm = env.success_depth_ratio * workpiece.hole_depth * 1000.0
            pol = make_policy(pname, args.wrench, workpiece.exposed_length, workpiece.hole_depth)
            eps: list[EpisodeResult] = []
            for idx, off in enumerate(offsets):
                ep = run_episode(env, pol, offset=off, record_trace=(idx == rep_idx))
                eps.append(ep)
                if idx == rep_idx:
                    rep_traces[combo_label] = ep
            summary_results[combo_label] = eps
            n_ok = sum(1 for e in eps if e.success)
            print(f"  Completed [{combo_label:22s}]: {n_ok}/{len(eps)} succeeded.")

    print_comparison_table(summary_results)

    assert success_depth_mm is not None
    save_comparison_plot(
        summary_results=summary_results,
        rep_traces=rep_traces,
        rep_offset_mm=rep_offset_mm,
        hole_radius_mm=hole_radius_mm,
        chamfer_outer_radius_mm=chamfer_outer_radius_mm,
        success_depth_mm=success_depth_mm,
        wrench_source=args.wrench,
        offset_mm=args.offset_mm,
        out_path=args.plot_out,
    )


if __name__ == "__main__":
    main()
