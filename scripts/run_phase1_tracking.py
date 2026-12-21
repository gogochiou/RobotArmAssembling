"""Phase 1 tracking demonstration: Torque Impedance vs. Position Diff-IK.

Examples:
    # Headless comparison + plot saved to outputs/phase1_tracking.png
    uv run python scripts/run_phase1_tracking.py

    # Interactive 3D MuJoCo viewer with Torque Impedance
    uv run python scripts/run_phase1_tracking.py --mode impedance --viewer

    # Interactive 3D MuJoCo viewer with Position Diff-IK
    uv run python scripts/run_phase1_tracking.py --mode diff_ik --viewer
"""

from __future__ import annotations

import argparse
import math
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

from controllers import DiffIKController, TaskSpaceImpedanceController
from controllers.math_utils import quat_error_rotvec, quat_mul, rotvec_to_quat
from envs import BaseArmEnv
from planning import Waypoint
from policies import WaypointFollowerPolicy


def build_demo_waypoints(start_pos: np.ndarray, start_quat: np.ndarray) -> list[Waypoint]:
    """Build a 4-waypoint 3D trajectory exercising translation + pitch/yaw rotation."""
    q_yaw_pos = quat_mul(rotvec_to_quat(np.array([0.0, 0.0, math.radians(25.0)])), start_quat)
    q_tilt = quat_mul(
        rotvec_to_quat(np.array([math.radians(12.0), math.radians(-10.0), math.radians(-20.0)])),
        start_quat,
    )
    return [
        Waypoint(pos=start_pos + np.array([0.08, 0.12, 0.06]), quat=start_quat, duration=1.5, hold_time=0.4),
        Waypoint(pos=start_pos + np.array([0.12, -0.10, 0.02]), quat=q_yaw_pos, duration=1.8, hold_time=0.4),
        Waypoint(pos=start_pos + np.array([-0.04, -0.06, -0.08]), quat=q_tilt, duration=1.8, hold_time=0.4),
        Waypoint(pos=start_pos.copy(), quat=start_quat.copy(), duration=1.6, hold_time=0.6),
    ]


def run_rollout(
    controller_name: str,
    use_viewer: bool = False,
) -> dict[str, np.ndarray | float | str]:
    if controller_name == "impedance":
        controller = TaskSpaceImpedanceController()
        label = "Torque: TaskSpaceImpedance"
    elif controller_name == "diff_ik":
        controller = DiffIKController()
        label = "Position: DiffIK (mjctrl)"
    else:
        raise ValueError(f"Unknown mode: {controller_name!r}")

    env = BaseArmEnv(controller=controller)
    obs = env.reset()
    waypoints = build_demo_waypoints(obs.tcp_pos, obs.tcp_quat)
    policy = WaypointFollowerPolicy(waypoints=waypoints)
    policy.reset(obs)

    times: list[float] = []
    ref_pos_list: list[np.ndarray] = []
    act_pos_list: list[np.ndarray] = []
    pos_err_mm: list[float] = []
    rot_err_deg: list[float] = []
    tau_norm: list[float] = []

    total_time = policy.trajectory.total_duration
    num_steps = int(math.ceil(total_time / env.dt)) + 1

    def step_once(current_obs):
        cmd = policy.act(current_obs)
        sample = policy.last_sample
        assert sample is not None
        next_obs, _ = env.step(cmd)

        p_err = float(np.linalg.norm(sample.pos - next_obs.tcp_pos) * 1000.0)
        r_err = float(math.degrees(np.linalg.norm(quat_error_rotvec(sample.quat, next_obs.tcp_quat))))
        times.append(next_obs.time)
        ref_pos_list.append(sample.pos.copy())
        act_pos_list.append(next_obs.tcp_pos.copy())
        pos_err_mm.append(p_err)
        rot_err_deg.append(r_err)
        tau_norm.append(float(np.linalg.norm(next_obs.tau_measured)))
        return next_obs

    if use_viewer:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            for _ in range(num_steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                obs = step_once(obs)
                viewer.sync()
                elapsed = time.perf_counter() - t0
                if elapsed < env.dt:
                    time.sleep(env.dt - elapsed)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    else:
        for _ in range(num_steps):
            obs = step_once(obs)

    pos_err_arr = np.array(pos_err_mm)
    rot_err_arr = np.array(rot_err_deg)
    # Steady-state window: final 0.3 s of the last dwell segment.
    ss_steps = max(1, int(0.3 / env.dt))
    ss_pos_mm = float(np.mean(pos_err_arr[-ss_steps:]))
    ss_rot_deg = float(np.mean(rot_err_arr[-ss_steps:]))

    print(
        f"[{label:26s}] mode={env.scene_cfg.actuation_mode:8s} | "
        f"max_pos={pos_err_arr.max():.2f} mm, rms_pos={np.sqrt(np.mean(pos_err_arr**2)):.2f} mm, "
        f"steady_pos={ss_pos_mm:.3f} mm | "
        f"max_rot={rot_err_arr.max():.2f} deg, steady_rot={ss_rot_deg:.3f} deg"
    )

    return {
        "label": label,
        "times": np.array(times),
        "ref_pos": np.array(ref_pos_list),
        "act_pos": np.array(act_pos_list),
        "pos_err_mm": pos_err_arr,
        "rot_err_deg": rot_err_arr,
        "tau_norm": np.array(tau_norm),
        "steady_pos_mm": ss_pos_mm,
        "steady_rot_deg": ss_rot_deg,
    }


def save_comparison_plot(results: list[dict], out_path: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    colors = ["#1d4ed8", "#15803d", "#b45309"]

    # Panel 1: Target vs Actual XYZ (first result's reference + each controller's actual Z/X)
    ref = results[0]["ref_pos"]
    t_ref = results[0]["times"]
    axes[0].plot(t_ref, ref[:, 0], "--", color="#64748b", lw=1.2, label="Ref X")
    axes[0].plot(t_ref, ref[:, 1], "--", color="#94a3b8", lw=1.2, label="Ref Y")
    axes[0].plot(t_ref, ref[:, 2], "--", color="#cbd5e1", lw=1.2, label="Ref Z")
    for i, res in enumerate(results):
        c = colors[i % len(colors)]
        act = res["act_pos"]
        axes[0].plot(res["times"], act[:, 0], color=c, lw=1.3, alpha=0.9, label=f"{res['label']} (X)")
        axes[0].plot(res["times"], act[:, 1], color=c, lw=1.0, alpha=0.65)
        axes[0].plot(res["times"], act[:, 2], color=c, lw=1.0, alpha=0.45)
    axes[0].set_ylabel("TCP Position [m]")
    axes[0].set_title("Phase 1 Trajectory Tracking: Torque Impedance vs. Position Diff-IK")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8.5, ncol=2)

    # Panel 2: Position tracking error [mm]
    for i, res in enumerate(results):
        c = colors[i % len(colors)]
        axes[1].plot(
            res["times"],
            res["pos_err_mm"],
            color=c,
            lw=1.5,
            label=f"{res['label']} (steady={res['steady_pos_mm']:.3f} mm)",
        )
    axes[1].axhline(1.0, color="#dc2626", ls=":", lw=1.0, label="1.0 mm steady target")
    axes[1].set_ylabel("Pos Error [mm]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    # Panel 3: Orientation tracking error [deg]
    for i, res in enumerate(results):
        c = colors[i % len(colors)]
        axes[2].plot(
            res["times"],
            res["rot_err_deg"],
            color=c,
            lw=1.5,
            label=f"{res['label']} (steady={res['steady_rot_deg']:.3f} deg)",
        )
    axes[2].axhline(1.0, color="#dc2626", ls=":", lw=1.0, label="1.0 deg steady target")
    axes[2].set_ylabel("Rot Error [deg]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved tracking comparison plot to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Franka Panda trajectory tracking demo.")
    parser.add_argument(
        "--mode",
        choices=["compare", "impedance", "diff_ik"],
        default="compare",
        help="Controller mode to run (default: compare both).",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive MuJoCo 3D viewer (supported for impedance or diff_ik).",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=ROOT / "outputs" / "phase1_tracking.png",
        help="Output path for tracking comparison plot.",
    )
    args = parser.parse_args()

    if args.mode == "compare":
        if args.viewer:
            print("Note: --viewer runs sequentially on impedance then diff_ik.")
        results = [
            run_rollout("impedance", use_viewer=args.viewer),
            run_rollout("diff_ik", use_viewer=args.viewer),
        ]
    else:
        results = [run_rollout(args.mode, use_viewer=args.viewer)]

    save_comparison_plot(results, args.plot_out)


if __name__ == "__main__":
    main()
