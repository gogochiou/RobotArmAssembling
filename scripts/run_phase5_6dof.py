"""Phase 5 interactive SE(3) 6-DoF blind assembly runner & visualizer.

Examples:
    # Horizontal side-insertion with SE(3) impedance + 6D admittance docking
    uv run python scripts/run_phase5_6dof.py --pose horizontal --policy admittance --controller impedance_se3 --episodes 3

    # 30-deg tilted insertion with live MuJoCo viewer
    uv run python scripts/run_phase5_6dof.py --pose tilted30 --policy tilt_align --controller impedance_se3 --viewer
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from envs import AssemblyEnv
from eval import (
    DEFAULT_CONTROLLERS,
    DEFAULT_POLICIES,
    BenchmarkRunner,
    ScenarioConfig,
    make_rl_policy_spec,
    plot_6d_ft_trace,
)
from eval.runner import _configure_policy_for_scenario
from sim import (
    HOME_QPOS,
    HORIZONTAL_HOME_QPOS,
    HORIZONTAL_SOCKET_POS,
    HORIZONTAL_SOCKET_QUAT,
    TILTED_30_HOME_QPOS,
    TILTED_30_SOCKET_POS,
    TILTED_30_SOCKET_QUAT,
    AssemblySceneConfig,
    rod_insert,
)

_POSE_PRESETS = {
    "vertical": ((0.485, 0.0, 0.0005), (1.0, 0.0, 0.0, 0.0), tuple(float(v) for v in HOME_QPOS), 0.0, 0.0),
    "horizontal": (
        HORIZONTAL_SOCKET_POS,
        HORIZONTAL_SOCKET_QUAT,
        tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
        0.0,
        math.radians(2.0),
    ),
    "tilted30": (
        TILTED_30_SOCKET_POS,
        TILTED_30_SOCKET_QUAT,
        tuple(float(v) for v in TILTED_30_HOME_QPOS),
        0.002,
        0.0,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 SE(3) 6-DoF blind assembly demo.")
    parser.add_argument("--pose", choices=tuple(_POSE_PRESETS.keys()), default="horizontal")
    parser.add_argument(
        "--policy",
        choices=tuple(DEFAULT_POLICIES.keys()) + ("rl_residual",),
        default="admittance",
    )
    parser.add_argument(
        "--rl-checkpoint",
        type=Path,
        default=Path("checkpoints/phase6/rod_vices10d.pt"),
        help="Actor-only Phase 6 checkpoint path used when --policy rl_residual.",
    )
    parser.add_argument(
        "--force-limit",
        type=float,
        default=14.0,
        help="FORGE force-limit conditioning [N] used when --policy rl_residual.",
    )
    parser.add_argument("--controller", choices=tuple(DEFAULT_CONTROLLERS.keys()), default="impedance_se3")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-duration", type=float, default=55.0)
    parser.add_argument("--viewer", action="store_true", help="Launch live MuJoCo viewer for 1 episode.")
    parser.add_argument("--plot-out", type=Path, default=None, help="Optional PNG path for 6D F/T trace.")
    args = parser.parse_args()

    s_pos, s_quat, q0, z_rng, tilt_rng = _POSE_PRESETS[args.pose]
    wp = rod_insert()
    sc = ScenarioConfig(
        name=f"demo_{args.pose}",
        description=f"{args.pose} pose, 8 mm rod",
        workpiece=wp,
        offset_xy_range=0.004,
        offset_z_range=z_rng,
        offset_tilt_range=tilt_rng,
        nominal_socket_pos=s_pos,
        nominal_socket_quat=s_quat,
        initial_qpos=q0,
        disable_arm_collisions=False,
        max_duration_s=args.max_duration,
    )

    policy_spec = (
        make_rl_policy_spec(
            args.rl_checkpoint,
            force_limit_n=args.force_limit,
            label="RLResidual",
            name="rl_residual",
        )
        if args.policy == "rl_residual"
        else DEFAULT_POLICIES[args.policy]
    )

    if args.viewer:
        ctrl = DEFAULT_CONTROLLERS[args.controller].factory()
        policy = policy_spec.factory(wp, "ft")
        _configure_policy_for_scenario(policy, sc)
        attach_hook = getattr(policy, "attach_controller", None)
        if callable(attach_hook):
            attach_hook(ctrl)
        env = AssemblyEnv(
            controller=ctrl,
            scene_cfg=AssemblySceneConfig(
                actuation_mode=ctrl.actuation_mode,
                workpiece=wp,
                nominal_socket_pos=s_pos,
                nominal_socket_quat=s_quat,
                initial_qpos=q0,
                disable_arm_collisions=False,
            ),
            offset_xy_range=sc.offset_xy_range,
            offset_z_range=z_rng,
            offset_tilt_range=tilt_rng,
            seed=args.seed,
        )
        obs = env.reset(seed=args.seed)
        policy.reset(obs)
        max_steps = int(round(args.max_duration / env.dt))
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            for _ in range(max_steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                cmd = policy.act(obs)
                obs, info = env.step(cmd)
                viewer.sync()
                sleep_s = env.dt - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                if info["is_inserted"] and getattr(policy, "is_seated", False):
                    print(
                        f"Seated at t={obs.time:.2f}s | depth={info['insertion_depth']*1000:.2f} mm | "
                        f"tilt={math.degrees(info['tilt_error_rad']):.2f} deg | "
                        f"500Hz pk={info['episode_peak_contact_force']:.2f} N | "
                        f"illegal={info['illegal_collision_count']}"
                    )
                    break
        return

    runner = BenchmarkRunner(
        policies=[policy_spec],
        controllers=[DEFAULT_CONTROLLERS[args.controller]],
        scenarios=[sc],
        num_episodes=args.episodes,
        seed=args.seed,
        verbose=True,
    )
    report = runner.run()
    if args.plot_out is not None:
        plot_6d_ft_trace(
            report.traces_for_scenario(sc.name),
            sc,
            report.trace_offsets_mm[sc.name],
            args.plot_out,
        )
        print(f"Saved trace figure to {args.plot_out}")


if __name__ == "__main__":
    main()
