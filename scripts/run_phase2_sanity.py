"""Phase 2 physics & F/T sensing sanity check for blind peg-in-hole assembly.

Runs three verification scenarios on the 8 mm cylindrical peg (or 12x8 mm rect peg)
with either ``TaskSpaceImpedanceController`` (torque) or ``DiffIKController`` (position):
1. Zero-offset insertion ``(dx=0, dy=0, dyaw=0)``: slowly presses the peg all the
   way into the chamfered hole and verifies ``is_inserted == True``, smooth
   contact force, and no NaNs.
2. Eccentric 3 mm rim collisions (``dx=+3 mm``, ``dx=-3 mm``, ``dy=+3 mm``):
   verifies clear ``Fz > 0`` rise, directional bending moments, and tight
   agreement between ``wrench_ft`` and ``wrench_jac``.
3. Eccentric 1.5 mm chamfer collisions (``dx=+1.5 mm``, ``dx=-1.5 mm``):
   verifies clear opposite-sign lateral centering force ``Fx`` from the 45-deg
   chamfer.

Examples:
    # Default: Torque Impedance + 8 mm rod -> outputs/phase2_sanity.png
    uv run python scripts/run_phase2_sanity.py

    # Position Diff-IK mode
    uv run python scripts/run_phase2_sanity.py --controller diff_ik

    # Rectangular 12x8 mm peg
    uv run python scripts/run_phase2_sanity.py --workpiece rect

    # Interactive 3D MuJoCo viewer
    uv run python scripts/run_phase2_sanity.py --viewer
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib
import mujoco
import mujoco.viewer
import numpy as np

from controllers import ActionCommand, DiffIKController, TaskSpaceImpedanceController
from envs import AssemblyEnv
from sim import AssemblySceneConfig, peg_insert_rect, rod_insert


def run_descent_episode(
    env: AssemblyEnv,
    offset: tuple[float, float, float],
    target_depth: float,
    hover_clearance: float = 0.008,
    settle_time: float = 0.9,
    descent_time: float = 1.8,
    dwell_time: float = 0.5,
    viewer=None,
) -> dict[str, np.ndarray | float | bool | dict]:
    """Align over the nominal hole, settle, descend smoothly, and dwell."""
    obs = env.reset(offset=offset)
    q_init = obs.tcp_quat.copy()
    z_exposed = env.workpiece.exposed_length

    p_hover = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exposed + hover_clearance])
    p_target = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exposed - target_depth])

    n_settle = max(1, int(round(settle_time / env.dt)))
    n_descent = max(1, int(round(descent_time / env.dt)))
    n_dwell = max(1, int(round(dwell_time / env.dt)))

    vz = (p_target[2] - p_hover[2]) / descent_time
    v_desc = np.array([0.0, 0.0, vz, 0.0, 0.0, 0.0], dtype=np.float64)

    times: list[float] = []
    depths_mm: list[float] = []
    lat_errs_mm: list[float] = []
    ft_list: list[np.ndarray] = []
    jac_list: list[np.ndarray] = []
    cnorm_list: list[float] = []
    step_peak_list: list[float] = []

    last_info = env.get_info()

    def do_step(cmd: ActionCommand) -> bool:
        nonlocal obs, last_info
        t0 = time.perf_counter()
        obs, last_info = env.step(cmd)
        assert np.all(np.isfinite(obs.q)), "NaN/Inf detected in joint positions!"
        assert np.all(np.isfinite(obs.tau_measured)), "NaN/Inf detected in tau_measured!"
        assert np.all(np.isfinite(obs.wrench_ft)), "NaN/Inf detected in wrench_ft!"
        assert np.all(np.isfinite(obs.wrench_jac)), "NaN/Inf detected in wrench_jac!"

        times.append(obs.time)
        depths_mm.append(last_info["insertion_depth"] * 1000.0)
        lat_errs_mm.append(last_info["lateral_error"] * 1000.0)
        ft_list.append(obs.wrench_ft.copy())
        jac_list.append(obs.wrench_jac.copy())
        cnorm_list.append(float(last_info["contact_force_norm"]))
        step_peak_list.append(float(last_info["step_peak_contact_force"]))

        if viewer is not None:
            if not viewer.is_running():
                return False
            viewer.sync()
            elapsed = time.perf_counter() - t0
            if elapsed < env.dt:
                time.sleep(env.dt - elapsed)
        return True

    # Phase A: move smoothly over nominal hole center and settle.
    p_start = obs.tcp_pos.copy()
    n_approach = max(1, n_settle // 2)
    for i in range(1, n_settle + 1):
        alpha = min(1.0, i / n_approach)
        pos = (1.0 - alpha) * p_start + alpha * p_hover
        if not do_step(ActionCommand(mode="pose", pos=pos, quat=q_init)):
            break

    # Phase B: steady vertical descent with feedforward velocity.
    for i in range(1, n_descent + 1):
        alpha = i / n_descent
        pos = (1.0 - alpha) * p_hover + alpha * p_target
        if not do_step(ActionCommand(mode="pose", pos=pos, quat=q_init, vel=v_desc)):
            break

    # Phase C: hold at target to inspect steady-state contact wrench.
    for _ in range(n_dwell):
        if not do_step(ActionCommand(mode="pose", pos=p_target, quat=q_init)):
            break

    ft_arr = np.array(ft_list)
    jac_arr = np.array(jac_list)
    ss_win = max(1, min(10, len(ft_arr)))

    # Peak lateral Fx index for chamfer contact summary.
    idx_fx_peak = int(np.argmax(np.abs(ft_arr[:, 0])))

    return {
        "offset": np.array(offset, dtype=np.float64),
        "times": np.array(times),
        "depths_mm": np.array(depths_mm),
        "lat_errs_mm": np.array(lat_errs_mm),
        "wrench_ft": ft_arr,
        "wrench_jac": jac_arr,
        "contact_force_norm": np.array(cnorm_list),
        "step_peak_contact_force": np.array(step_peak_list),
        "steady_ft": np.mean(ft_arr[-ss_win:], axis=0),
        "steady_jac": np.mean(jac_arr[-ss_win:], axis=0),
        "peak_fx_ft": float(ft_arr[idx_fx_peak, 0]),
        "peak_fx_jac": float(jac_arr[idx_fx_peak, 0]),
        "max_ft_jac_force_diff": float(np.max(np.abs(ft_arr[:, :3] - jac_arr[:, :3]))),
        "max_ft_jac_torque_diff": float(np.max(np.abs(ft_arr[:, 3:] - jac_arr[:, 3:]))),
        "final_info": last_info,
    }


def save_sanity_plot(
    res_zero: dict,
    res_pos_x: dict,
    res_neg_x: dict,
    res_pos_y: dict,
    res_chamfer_pos: dict,
    res_chamfer_neg: dict,
    success_depth_mm: float,
    out_path: Path,
    workpiece_name: str,
    controller_label: str,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 11.8), sharex=False)

    # Panel 1: Test 1 — Zero-offset insertion depth & Fz (wrench_ft vs wrench_jac)
    ax0 = axes[0]
    t0 = res_zero["times"]
    ax0.plot(t0, res_zero["depths_mm"], color="#1d4ed8", lw=2.0, label="Insertion Depth [mm]")
    ax0.axhline(
        success_depth_mm,
        color="#15803d",
        ls=":",
        lw=1.3,
        label=f"Success Threshold ({success_depth_mm:.2f} mm)",
    )
    ax0.set_ylabel("Depth [mm]", color="#1d4ed8")
    ax0.tick_params(axis="y", labelcolor="#1d4ed8")
    ax0.set_title(
        f"Phase 2 Sanity Check ({workpiece_name} · {controller_label}): Zero-Offset Insertion & F/T Signals"
    )
    ax0.grid(True, alpha=0.3)

    ax0_r = ax0.twinx()
    ax0_r.plot(t0, res_zero["wrench_ft"][:, 2], color="#dc2626", lw=1.8, label="wrench_ft Fz [N]")
    ax0_r.plot(
        t0, res_zero["wrench_jac"][:, 2], "--", color="#f97316", lw=1.5, label="wrench_jac Fz [N]"
    )
    ax0_r.set_ylabel("Contact Force Fz [N]", color="#dc2626")
    ax0_r.tick_params(axis="y", labelcolor="#dc2626")

    # Annotate the 500 Hz substep impact impulse without compressing the 0-7 N Fz axis.
    step_peaks = res_zero["step_peak_contact_force"]
    if len(step_peaks) > 0:
        idx_pk = int(np.argmax(step_peaks))
        t_pk = float(t0[idx_pk])
        f_pk = float(step_peaks[idx_pk])
        fz_at_pk = float(res_zero["wrench_ft"][idx_pk, 2])
        if f_pk > 0.0:
            ax0_r.axvline(t_pk, color="#7c3aed", ls=":", lw=1.1, alpha=0.75)
            ax0_r.plot(
                [t_pk],
                [fz_at_pk],
                marker="o",
                markersize=5.5,
                color="#7c3aed",
                zorder=5,
                label=f"500 Hz peak impulse = {f_pk:.1f} N @ t={t_pk:.2f} s",
            )
            ax0_r.annotate(
                f"500 Hz impulse\n{f_pk:.1f} N @ {t_pk:.2f}s",
                xy=(t_pk, fz_at_pk),
                xytext=(-98, -10),
                textcoords="offset points",
                fontsize=8.0,
                color="#5b21b6",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#c4b5fd", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0),
            )

    lines0, labels0 = ax0.get_legend_handles_labels()
    lines0_r, labels0_r = ax0_r.get_legend_handles_labels()
    ax0.legend(lines0 + lines0_r, labels0 + labels0_r, loc="upper left", fontsize=8.2)

    # Panel 2: Test 2a — Eccentric 3 mm Rim Contact Vertical Force Fz (ft vs jac)
    ax1 = axes[1]
    t_px = res_pos_x["times"]
    t_nx = res_neg_x["times"]
    ax1.plot(t_px, res_pos_x["wrench_ft"][:, 2], color="#1d4ed8", lw=1.9, label="dx=+3mm: Fz (ft)")
    ax1.plot(t_px, res_pos_x["wrench_jac"][:, 2], "--", color="#93c5fd", lw=1.5, label="dx=+3mm: Fz (jac)")
    ax1.plot(t_nx, res_neg_x["wrench_ft"][:, 2], color="#15803d", lw=1.5, alpha=0.85, label="dx=-3mm: Fz (ft)")
    ax1.plot(t_nx, res_neg_x["wrench_jac"][:, 2], ":", color="#86efac", lw=1.4, label="dx=-3mm: Fz (jac)")
    ax1.set_ylabel("Vertical Force Fz [N]")
    ax1.set_title("Eccentric Rim Contact (dx = ±3 mm): Vertical Reaction Force (wrench_ft vs. wrench_jac)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.2, ncol=2)

    # Panel 3: Test 2b — Eccentric 1.5 mm Chamfer Contact Lateral Centering Force Fx (ft vs jac)
    ax2 = axes[2]
    t_cp = res_chamfer_pos["times"]
    t_cn = res_chamfer_neg["times"]
    ax2.plot(
        t_cp,
        res_chamfer_pos["wrench_ft"][:, 0],
        color="#1d4ed8",
        lw=2.0,
        label="dx=+1.5mm: Fx (ft)",
    )
    ax2.plot(
        t_cp,
        res_chamfer_pos["wrench_jac"][:, 0],
        "--",
        color="#93c5fd",
        lw=1.5,
        label="dx=+1.5mm: Fx (jac)",
    )
    ax2.plot(
        t_cn,
        res_chamfer_neg["wrench_ft"][:, 0],
        color="#dc2626",
        lw=2.0,
        label="dx=-1.5mm: Fx (ft)",
    )
    ax2.plot(
        t_cn,
        res_chamfer_neg["wrench_jac"][:, 0],
        "--",
        color="#fca5a5",
        lw=1.5,
        label="dx=-1.5mm: Fx (jac)",
    )
    ax2.axhline(0.0, color="#64748b", lw=0.8)
    ax2.set_ylabel("Lateral Force Fx [N]")
    ax2.set_title("Eccentric Chamfer Contact (dx = ±1.5 mm): Directional Opposite-Sign Centering Force Fx")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.2, ncol=2)

    # Panel 4: Test 2c — Eccentric 3 mm Bending Moments (Ty for dx=±3mm, Tx for dy=+3mm)
    ax3 = axes[3]
    t_py = res_pos_y["times"]
    ax3.plot(
        t_px,
        res_pos_x["wrench_ft"][:, 4] * 1000.0,
        color="#1d4ed8",
        lw=2.0,
        label="dx=+3mm: Ty (ft)",
    )
    ax3.plot(
        t_px,
        res_pos_x["wrench_jac"][:, 4] * 1000.0,
        "--",
        color="#93c5fd",
        lw=1.5,
        label="dx=+3mm: Ty (jac)",
    )
    ax3.plot(
        t_nx,
        res_neg_x["wrench_ft"][:, 4] * 1000.0,
        color="#dc2626",
        lw=2.0,
        label="dx=-3mm: Ty (ft)",
    )
    ax3.plot(
        t_nx,
        res_neg_x["wrench_jac"][:, 4] * 1000.0,
        "--",
        color="#fca5a5",
        lw=1.5,
        label="dx=-3mm: Ty (jac)",
    )
    ax3.plot(
        t_py,
        res_pos_y["wrench_ft"][:, 3] * 1000.0,
        color="#15803d",
        lw=1.8,
        label="dy=+3mm: Tx (ft)",
    )
    ax3.plot(
        t_py,
        res_pos_y["wrench_jac"][:, 3] * 1000.0,
        "--",
        color="#86efac",
        lw=1.4,
        label="dy=+3mm: Tx (jac)",
    )
    ax3.axhline(0.0, color="#64748b", lw=0.8)
    ax3.set_ylabel("World Torque at TCP [mN·m]")
    ax3.set_xlabel("Time [s]")
    ax3.set_title("Directional Eccentric Bending Moments (dx = ±3 mm, dy = +3 mm): wrench_ft vs. wrench_jac")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8.2, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Phase 2 F/T sanity plot to: {out_path}")


def print_summary(label: str, res: dict) -> None:
    info = res["final_info"]
    ft = res["steady_ft"]
    jac = res["steady_jac"]
    print(
        f"[{label:16s}] inserted={str(info['is_inserted']):5s} | "
        f"depth={info['insertion_depth']*1000:5.2f} mm | "
        f"lat_err={info['lateral_error']*1000:5.2f} mm | "
        f"ncon={info['ncon']:2d} | cnorm={info['contact_force_norm']:5.2f} N | "
        f"ep_peak={info['episode_peak_contact_force']:5.2f} N"
    )
    print(
        f"   steady wrench_ft : F=[{ft[0]:+6.3f}, {ft[1]:+6.3f}, {ft[2]:+6.3f}] N, "
        f"T=[{ft[3]*1000:+7.2f}, {ft[4]*1000:+7.2f}, {ft[5]*1000:+7.2f}] mN·m"
    )
    print(
        f"   steady wrench_jac: F=[{jac[0]:+6.3f}, {jac[1]:+6.3f}, {jac[2]:+6.3f}] N, "
        f"T=[{jac[3]*1000:+7.2f}, {jac[4]*1000:+7.2f}, {jac[5]*1000:+7.2f}] mN·m"
    )
    print(
        f"   max |ft - jac|   : dF={res['max_ft_jac_force_diff']:.4f} N, "
        f"dT={res['max_ft_jac_torque_diff']*1000:.3f} mN·m | "
        f"peak Fx (ft/jac)={res['peak_fx_ft']:+.3f}/{res['peak_fx_jac']:+.3f} N"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 assembly physics & F/T sanity check.")
    parser.add_argument(
        "--workpiece",
        choices=["rod", "rect"],
        default="rod",
        help="Workpiece geometry to test (default: rod).",
    )
    parser.add_argument(
        "--controller",
        choices=["impedance", "diff_ik"],
        default="impedance",
        help="Low-level controller / actuation mode (default: impedance).",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Run interactively in the MuJoCo 3D viewer.",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=ROOT / "outputs" / "phase2_sanity.png",
        help="Output path for F/T sanity comparison plot.",
    )
    args = parser.parse_args()

    workpiece = rod_insert() if args.workpiece == "rod" else peg_insert_rect()
    if args.controller == "impedance":
        controller = TaskSpaceImpedanceController()
        controller_label = "Torque: TaskSpaceImpedance"
        zero_target_depth = workpiece.hole_depth + 0.005
        rim_push_depth = 0.015
        chamfer_push_depth = 0.012
    else:
        controller = DiffIKController()
        controller_label = "Position: DiffIK"
        zero_target_depth = workpiece.hole_depth
        rim_push_depth = 0.00025
        chamfer_push_depth = 0.0015

    scene_cfg = AssemblySceneConfig(
        actuation_mode=controller.actuation_mode,
        workpiece=workpiece,
    )
    env = AssemblyEnv(controller=controller, scene_cfg=scene_cfg)

    obs0 = env.reset(offset=(0.0, 0.0, 0.0))
    info0 = env.get_info()
    print(
        f"Scene ready ({workpiece.name} | {controller_label}): "
        f"initial tip_in_mouth = {np.round(info0['tip_in_mouth'] * 1000.0, 2)} mm, "
        f"ncon = {info0['ncon']}, nominal_hole_pos = {np.round(obs0.nominal_hole_pos, 4)}"
    )
    print("-" * 98)

    def run_all(viewer=None):
        r_zero = run_descent_episode(
            env, offset=(0.0, 0.0, 0.0), target_depth=zero_target_depth, viewer=viewer
        )
        r_px = run_descent_episode(
            env, offset=(0.003, 0.0, 0.0), target_depth=rim_push_depth, viewer=viewer
        )
        r_nx = run_descent_episode(
            env, offset=(-0.003, 0.0, 0.0), target_depth=rim_push_depth, viewer=viewer
        )
        r_py = run_descent_episode(
            env, offset=(0.0, 0.003, 0.0), target_depth=rim_push_depth, viewer=viewer
        )
        r_cp = run_descent_episode(
            env, offset=(0.0015, 0.0, 0.0), target_depth=chamfer_push_depth, viewer=viewer
        )
        r_cn = run_descent_episode(
            env, offset=(-0.0015, 0.0, 0.0), target_depth=chamfer_push_depth, viewer=viewer
        )
        return r_zero, r_px, r_nx, r_py, r_cp, r_cn

    if args.viewer:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            res_zero, res_px, res_nx, res_py, res_cp, res_cn = run_all(viewer=viewer)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    else:
        res_zero, res_px, res_nx, res_py, res_cp, res_cn = run_all(viewer=None)

    print_summary("Test1 zero", res_zero)
    print_summary("Test2 dx=+3mm", res_px)
    print_summary("Test2 dx=-3mm", res_nx)
    print_summary("Test2 dy=+3mm", res_py)
    print_summary("Test3 dx=+1.5mm", res_cp)
    print_summary("Test3 dx=-1.5mm", res_cn)

    # Sanity assertions valid across both controllers
    assert res_zero["final_info"]["is_inserted"], "Zero-offset insertion failed!"
    assert res_px["steady_ft"][2] > 2.0, "Expected clear Fz > 2 N on dx=+3 mm contact!"
    assert res_nx["steady_ft"][2] > 2.0, "Expected clear Fz > 2 N on dx=-3 mm contact!"
    assert res_px["steady_ft"][4] > res_nx["steady_ft"][4] + 0.01, (
        "Expected Ty(dx=+3mm) > Ty(dx=-3mm) directional moment shift!"
    )
    assert res_py["steady_ft"][3] < -0.005, "Expected negative Tx on dy=+3 mm rim contact!"
    assert res_cp["peak_fx_ft"] > 0.2 and res_cn["peak_fx_ft"] < -0.2, (
        "Expected opposite-sign lateral centering force Fx on dx=±1.5 mm chamfer contact!"
    )
    if args.controller == "impedance":
        assert res_px["steady_ft"][4] > 0.005 and res_nx["steady_ft"][4] < -0.005

    success_depth_mm = env.success_depth_ratio * workpiece.hole_depth * 1000.0
    save_sanity_plot(
        res_zero,
        res_px,
        res_nx,
        res_py,
        res_cp,
        res_cn,
        success_depth_mm,
        args.plot_out,
        workpiece.name,
        controller_label,
    )


if __name__ == "__main__":
    main()
