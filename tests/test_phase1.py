"""Phase 1 verification tests: scene builder, controllers, trajectory, and BaseArmEnv."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from controllers import (
    ActionCommand,
    DiffIKController,
    DirectTorqueController,
    JointPDController,
    JointPositionController,
    TaskImpedanceConfig,
    TaskSpaceImpedanceController,
)
from controllers.math_utils import (
    quat_error_rotvec,
    quat_mul,
    quat_slerp,
    rotvec_to_quat,
)
from envs import BaseArmEnv
from planning import MultiWaypointTrajectory, Waypoint
from policies import WaypointFollowerPolicy
from sim import EFFORT_LIMITS, HOME_QPOS, PandaSceneConfig, build_panda_model


def test_scene_builder_dual_actuation_and_gravcomp() -> None:
    """Both torque and position scenes hold HOME_QPOS steadily without sagging."""
    for mode in ("torque", "position"):
        cfg = PandaSceneConfig(actuation_mode=mode)
        model, data = build_panda_model(cfg)
        assert model.nu == 7
        assert model.nsensor == 2

        q0 = data.qpos[:7].copy()
        for _ in range(100):  # 0.2 s at 500 Hz
            mujoco.mj_step(model, data)

        drift = float(np.max(np.abs(data.qpos[:7] - q0)))
        assert drift < 1e-3, f"{mode} mode drifted by {drift:.5f} rad under gravcomp"


def test_env_rejects_actuation_mode_mismatch() -> None:
    """BaseArmEnv must fail fast if scene_cfg conflicts with controller.actuation_mode."""
    with pytest.raises(ValueError, match="Actuation mode mismatch"):
        BaseArmEnv(
            controller=DiffIKController(),
            scene_cfg=PandaSceneConfig(actuation_mode="torque"),
        )

    with pytest.raises(ValueError, match="Actuation mode mismatch"):
        BaseArmEnv(
            controller=TaskSpaceImpedanceController(),
            scene_cfg=PandaSceneConfig(actuation_mode="position"),
        )


def test_minimum_jerk_trajectory_boundary_and_slerp() -> None:
    p0 = np.array([0.4, 0.0, 0.3])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = rotvec_to_quat(np.array([0.0, 0.0, math.pi / 2.0]))
    p1 = np.array([0.5, 0.1, 0.4])

    traj = MultiWaypointTrajectory(
        start_pos=p0,
        start_quat=q0,
        waypoints=[Waypoint(pos=p1, quat=q1, duration=1.0, hold_time=0.2)],
    )
    assert math.isclose(traj.total_duration, 1.2)

    s_start = traj.sample(0.0)
    assert np.allclose(s_start.pos, p0)
    assert np.allclose(s_start.vel, 0.0)
    assert not s_start.finished

    s_mid = traj.sample(0.5)
    assert np.allclose(s_mid.pos, 0.5 * (p0 + p1), atol=1e-6)
    assert np.allclose(s_mid.quat, quat_slerp(q0, q1, 0.5), atol=1e-6)
    assert s_mid.vel[0] > 0.0 and s_mid.vel[5] > 0.0

    s_hold = traj.sample(1.1)
    assert np.allclose(s_hold.pos, p1)
    assert np.allclose(s_hold.vel, 0.0)
    assert not s_hold.finished

    s_end = traj.sample(1.2)
    assert np.allclose(s_end.pos, p1)
    assert np.linalg.norm(quat_error_rotvec(q1, s_end.quat)) < 1e-6
    assert s_end.finished


def test_task_impedance_leash_caps_force() -> None:
    """A huge step target must be bounded by leash_pos so torque stays well-behaved."""
    cfg = TaskImpedanceConfig(k_pos=400.0, leash_pos=0.02, posture_kp=0.0)
    ctrl = TaskSpaceImpedanceController(cfg)
    model, data = build_panda_model(PandaSceneConfig(actuation_mode="torque"))
    ctrl.reset(model, data)

    cmd_near = ActionCommand(mode="pose", pos=np.array([0.45, 0.0, 0.35]) + np.array([0.02, 0.0, 0.0]))
    cmd_far = ActionCommand(mode="pose", pos=np.array([0.45, 0.0, 0.35]) + np.array([2.0, 0.0, 0.0]))

    ctrl.on_policy_step(model, data, cmd_far)
    tau_far = ctrl.compute_ctrl(model, data, cmd_far)
    assert np.all(np.isfinite(tau_far))
    assert np.all(np.abs(tau_far) <= EFFORT_LIMITS + 1e-9)

    # Because leash_pos clips error norm to 0.02 m, far target produces bounded force <= K * leash = 8 N.
    ctrl.on_policy_step(model, data, cmd_near)
    tau_near = ctrl.compute_ctrl(model, data, cmd_near)
    assert np.linalg.norm(tau_far) <= np.linalg.norm(tau_near) * 1.5 + 1.0


@pytest.mark.parametrize(
    "controller_factory",
    [
        lambda: TaskSpaceImpedanceController(),
        lambda: DiffIKController(),
    ],
)
def test_phase1_multi_waypoint_tracking_accuracy(controller_factory) -> None:
    """Both Torque Impedance and Position Diff-IK must meet < 1 mm and < 1 deg steady-state criteria."""
    env = BaseArmEnv(controller=controller_factory())
    obs = env.reset()
    p0, q0 = obs.tcp_pos.copy(), obs.tcp_quat.copy()

    q_rot = quat_mul(
        rotvec_to_quat(np.array([math.radians(10.0), math.radians(-8.0), math.radians(20.0)])),
        q0,
    )
    waypoints = [
        Waypoint(pos=p0 + np.array([0.07, 0.09, 0.04]), quat=q0, duration=1.2, hold_time=0.3),
        Waypoint(pos=p0 + np.array([0.05, -0.08, -0.05]), quat=q_rot, duration=1.5, hold_time=0.5),
    ]
    policy = WaypointFollowerPolicy(waypoints=waypoints)
    policy.reset(obs)

    steps = int(math.ceil(policy.trajectory.total_duration / env.dt)) + 5
    for _ in range(steps):
        cmd = policy.act(obs)
        obs, _ = env.step(cmd)
        assert np.all(np.isfinite(obs.q))
        assert np.all(np.isfinite(obs.tau_measured))
        assert np.all(np.isfinite(obs.wrench_ft))

    final_wp = waypoints[-1]
    assert final_wp.quat is not None
    pos_err_mm = float(np.linalg.norm(final_wp.pos - obs.tcp_pos) * 1000.0)
    rot_err_deg = float(math.degrees(np.linalg.norm(quat_error_rotvec(final_wp.quat, obs.tcp_quat))))

    assert pos_err_mm < 1.0, f"Steady-state position error {pos_err_mm:.3f} mm >= 1.0 mm"
    assert rot_err_deg < 1.0, f"Steady-state orientation error {rot_err_deg:.3f} deg >= 1.0 deg"


def test_joint_pd_and_joint_position_and_direct_torque() -> None:
    """Verify JointPD, JointPosition, and DirectTorque controllers operate cleanly."""
    target_q = HOME_QPOS + np.array([0.15, -0.1, 0.1, 0.1, -0.1, 0.1, 0.15])

    for ctrl in (JointPDController(), JointPositionController()):
        env = BaseArmEnv(controller=ctrl)
        obs = env.reset()
        cmd = ActionCommand(mode="joint_pos", joint_pos=target_q)
        for _ in range(100):  # 2.0 s
            obs, _ = env.step(cmd)
        max_q_err = float(np.max(np.abs(target_q - obs.q)))
        assert max_q_err < 0.01, f"{type(ctrl).__name__} joint error {max_q_err:.4f} rad"
        assert np.all(np.isfinite(obs.tau_measured))

    # DirectTorqueController clips above Franka limits and stays stable with zero torque.
    env_tau = BaseArmEnv(controller=DirectTorqueController())
    obs = env_tau.reset()
    obs, _ = env_tau.step(ActionCommand(mode="torque", torque=np.zeros(7)))
    assert np.allclose(obs.tau_measured, 0.0, atol=1e-6)
    raw = DirectTorqueController().compute_ctrl(
        env_tau.model, env_tau.data, ActionCommand(mode="torque", torque=np.full(7, 500.0))
    )
    assert np.allclose(raw, EFFORT_LIMITS)
