"""Phase 6.3 deployment, isolation, safety shield, and end-to-end Zero-Shot tests."""

from __future__ import annotations

import inspect
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from controllers import DiffIKController, TaskImpedanceConfig, TaskSpaceImpedanceController
from controllers.math_utils import quat_inv, quat_mul, quat_normalize, quat_to_rotvec, rotvec_to_quat, swing_twist_axis
from controllers.task_frame import TaskFrame
from envs import AssemblyEnv
from envs.base_arm_env import Observation
from eval import (
    DEFAULT_CONTROLLERS,
    BenchmarkRunner,
    make_rl_policy_spec,
    plot_rl_stiffness_trace,
    resolve_scenarios,
)
from policies import RLResidualPolicy, RLResidualPolicyConfig
from sim import AssemblySceneConfig, rod_insert

CKPT_VICES = Path("checkpoints/phase6/rod_vices10d.pt")
CKPT_POSE6D = Path("checkpoints/phase6/rod_pose6d.pt")
CKPT_AXIAL = Path("checkpoints/phase6/ablation_axial_rod_vices10d.pt")


def _make_dummy_obs(
    *,
    tip_pos_T: np.ndarray,
    tf: TaskFrame,
    tcp_vel: np.ndarray | None = None,
    wrench_ft: np.ndarray | None = None,
    tcp_quat: np.ndarray | None = None,
    exposed_length: float = 0.035,
    t: float = 0.0,
) -> Observation:
    q_tcp = tf.target_tcp_quat if tcp_quat is None else quat_normalize(tcp_quat)
    p_tcp = tf.tip_pivot_tcp_pos(tip_pos_T, q_tcp, exposed_length)
    return Observation(
        q=np.zeros(7, dtype=np.float64),
        dq=np.zeros(7, dtype=np.float64),
        tau_measured=np.zeros(7, dtype=np.float64),
        tcp_pos=p_tcp,
        tcp_quat=q_tcp,
        tcp_vel=np.zeros(6, dtype=np.float64) if tcp_vel is None else np.asarray(tcp_vel, dtype=np.float64),
        wrench_ft=np.zeros(6, dtype=np.float64) if wrench_ft is None else np.asarray(wrench_ft, dtype=np.float64),
        wrench_jac=np.zeros(6, dtype=np.float64),
        nominal_hole_pos=tf.pos.copy(),
        nominal_hole_quat=tf.quat.copy(),
        time=float(t),
    )


def test_strict_no_vision_and_zero_gt_isolation() -> None:
    """Verify RLResidualPolicy source and inputs contain zero vision or ground-truth reads."""
    src = inspect.getsource(RLResidualPolicy)
    for forbidden in (
        "socket_offset",
        "socket_origin",
        "tip_in_mouth",
        "insertion_depth",
        "render",
        "camera",
        "depth_image",
        "rgb",
    ):
        assert forbidden not in src, f"Forbidden GT/vision reference {forbidden!r} in RLResidualPolicy"

    assert set(RLResidualPolicy.__mro__[0].__dict__)  # sanity
    policy = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_VICES))
    assert policy.obs_cfg.include_privileged is False


def test_graceful_no_torch_degradation() -> None:
    """Importing policies succeeds without torch; instantiating RLResidualPolicy fails clearly."""
    code = """
import builtins, sys
real_import = builtins.__import__
def block_torch(name, *a, **kw):
    if name == 'torch' or name.startswith('torch.'):
        raise ImportError('No module named torch (simulated)')
    return real_import(name, *a, **kw)
builtins.__import__ = block_torch
sys.path.insert(0, 'src')
import policies, eval
from policies import RLResidualPolicy, RLResidualPolicyConfig
assert hasattr(eval, 'make_rl_policy_spec')
try:
    RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path='checkpoints/phase6/rod_vices10d.pt'))
    raise AssertionError('Expected ImportError')
except ImportError as exc:
    assert 'uv sync --extra rl' in str(exc), f'Unexpected message: {exc}'
print('OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_checkpoint_config_fidelity_and_controller_guard() -> None:
    """Checkpoint embeds exact obs/action/spiral params; DiffIK is rejected with ValueError."""
    raw_vices = torch.load(CKPT_VICES, map_location="cpu", weights_only=False)
    raw_axial = torch.load(CKPT_AXIAL, map_location="cpu", weights_only=False)
    raw_pose6 = torch.load(CKPT_POSE6D, map_location="cpu", weights_only=False)

    p_vices = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_VICES))
    assert p_vices.action_cfg.action_mode == raw_vices["action_cfg"]["action_mode"] == "vices10d"
    assert p_vices.action_cfg.base_mode == raw_vices["action_cfg"]["base_mode"] == "spiral_compliant"
    assert p_vices.action_cfg.spiral_hole_enter_depth == pytest.approx(
        raw_vices["action_cfg"]["spiral_hole_enter_depth"]
    )
    assert p_vices.action_cfg.spiral_pitch == pytest.approx(raw_vices["action_cfg"]["spiral_pitch"])
    assert p_vices.action_cfg.spiral_speed == pytest.approx(raw_vices["action_cfg"]["spiral_speed"])
    assert p_vices.obs_cfg.history_len == raw_vices["obs_cfg"]["history_len"]
    assert p_vices.obs_cfg.include_privileged is False

    p_axial = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_AXIAL))
    assert p_axial.action_cfg.base_mode == raw_axial["action_cfg"]["base_mode"] == "compliant_axial"

    p_pose6 = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_POSE6D))
    assert p_pose6.action_cfg.action_mode == raw_pose6["action_cfg"]["action_mode"] == "pose6d"

    # Torque controller accepted; position-mode DiffIK rejected immediately.
    p_vices.attach_controller(TaskSpaceImpedanceController())
    with pytest.raises(ValueError, match="torque"):
        p_vices.attach_controller(DiffIKController())
    with pytest.raises(ValueError, match="torque"):
        RLResidualPolicy(
            RLResidualPolicyConfig(checkpoint_path=CKPT_VICES),
            controller=DiffIKController(),
        )


def test_low_force_tolerant_no_vision_seated_hold() -> None:
    """SEATED triggers cleanly at fn=0.5 N near bottom (and even 0 N at >=97% depth)."""
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))
    cfg = RLResidualPolicyConfig(checkpoint_path=CKPT_VICES, auto_tare=False, hole_depth=0.025)
    policy = RLResidualPolicy(cfg)
    policy.reset(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=0.0))

    # Fast-forward past APPROACH into RL_DOCK.
    t = 0.0
    for _ in range(100):
        t += 0.02
        policy.act(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=t))
        if policy.phase == "RL_DOCK":
            break
    assert policy.phase == "RL_DOCK"

    # Rule A: 95.6% depth, low velocity, low axial force fn = 0.5 N (< Phase 5 1.2 N threshold!).
    for _ in range(10):
        t += 0.02
        cmd = policy.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0239]),
                tf=tf,
                tcp_vel=np.zeros(6, dtype=np.float64),
                wrench_ft=np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
        if policy.is_seated:
            break
    assert policy.is_seated is True
    assert policy.phase == "SEATED"
    assert policy.rl_dock_time_s is not None and policy.rl_dock_time_s > 0.0
    assert cmd.stiffness is not None
    np.testing.assert_allclose(policy.current_stiffness_4d, [240.0, 500.0, 35.0, 35.0])

    # Rule B: 0.0 N force at 97.6% depth latches after 5 quiet steps.
    policy.reset(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=0.0))
    t = 0.0
    for _ in range(100):
        t += 0.02
        policy.act(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=t))
        if policy.phase == "RL_DOCK":
            break
    for _ in range(12):
        t += 0.02
        policy.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0244]),
                tf=tf,
                tcp_vel=np.zeros(6, dtype=np.float64),
                wrench_ft=np.zeros(6, dtype=np.float64),
                t=t,
            )
        )
        if policy.is_seated:
            break
    assert policy.is_seated is True


def test_safety_shield_force_and_tilt_trips() -> None:
    """Safety Shield trips, softens stiffness, and retreats on extreme force or tilt."""
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))
    cfg = RLResidualPolicyConfig(
        checkpoint_path=CKPT_VICES,
        auto_tare=False,
        safety_force_limit_n=40.0,
        safety_force_debounce_steps=2,
        safety_tilt_rad=math.radians(15.0),
        safety_retreat_dist=0.003,
    )
    policy = RLResidualPolicy(cfg)
    policy.reset(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=0.0))
    t = 0.0
    for _ in range(100):
        t += 0.02
        policy.act(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=t))
        if policy.phase == "RL_DOCK":
            break

    # 1. Extreme force (debounced 2 steps) -> trip, retreat upward, soften stiffness.
    obs_hi = _make_dummy_obs(
        tip_pos_T=np.array([0.0, 0.0, 0.001]),
        tf=tf,
        wrench_ft=np.array([0.0, 0.0, 50.0, 0.0, 0.0, 0.0], dtype=np.float64),
        t=t + 0.02,
    )
    policy.act(obs_hi)
    assert policy.safety_shield_trips == 0
    cmd_trip = policy.act(
        _make_dummy_obs(
            tip_pos_T=np.array([0.0, 0.0, 0.001]),
            tf=tf,
            wrench_ft=np.array([0.0, 0.0, 50.0, 0.0, 0.0, 0.0], dtype=np.float64),
            t=t + 0.04,
        )
    )
    assert policy.safety_shield_trips == 1
    np.testing.assert_allclose(policy.current_stiffness_4d, [180.0, 300.0, 18.0, 18.0])
    tip_cmd_T = tf.world_to_task_pos(tf.tip_pos_world(cmd_trip.pos, cmd_trip.quat, 0.035))
    assert tip_cmd_T[2] >= 0.0039  # retreated >= +2.9 mm upward from 0.001 m

    # 2. Extreme tilt (25 deg > 15 deg) -> immediate trip.
    q_tilted = quat_mul(rotvec_to_quat(np.array([math.radians(25.0), 0.0, 0.0])), tf.target_tcp_quat)
    policy.act(
        _make_dummy_obs(
            tip_pos_T=np.array([0.0, 0.0, 0.004]),
            tf=tf,
            tcp_quat=q_tilted,
            t=t + 0.06,
        )
    )
    assert policy.safety_shield_trips == 2


def test_single_step_cpu_loop_latency_under_2ms() -> None:
    """Full RLResidualPolicy.act() loop (obs build + CNN actor + adapter) runs < 2.0 ms on CPU."""
    torch.set_num_threads(1)
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))
    policy = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_VICES, auto_tare=False))
    policy.reset(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=0.0))
    t = 0.0
    for _ in range(100):
        t += 0.02
        policy.act(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=t))
        if policy.phase == "RL_DOCK":
            break

    obs = _make_dummy_obs(
        tip_pos_T=np.array([0.0, 0.0, 0.002]),
        tf=tf,
        wrench_ft=np.array([0.2, -0.3, 2.0, 0.0, 0.0, 0.0], dtype=np.float64),
        t=t,
    )
    for _ in range(25):
        t += 0.02
        obs.time = t
        policy.act(obs)

    lat_ms = []
    for _ in range(200):
        t += 0.02
        obs.time = t
        t0 = time.perf_counter()
        policy.act(obs)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(lat_ms))
    assert mean_ms < 2.0, f"RLResidualPolicy.act() mean latency {mean_ms:.3f} ms >= 2.0 ms"


def test_runner_integration_vertical_horizontal_payload_err_and_plot(tmp_path: Path) -> None:
    """End-to-end runner integration on vertical, Zero-Shot horizontal & payload_err + plotting."""
    spec = make_rl_policy_spec(CKPT_VICES, force_limit_n=14.0, label="RL-VICES10D", name="rl_vices10d")
    scenarios = resolve_scenarios("rod_standard,horizontal_rod,horizontal_payload_err")
    for sc in scenarios:
        sc.max_duration_s = 12.0  # fast integration smoke verifying handoff, LSQ, trace, & collisions

    runner = BenchmarkRunner(
        policies=[spec],
        controllers=[DEFAULT_CONTROLLERS["impedance_se3"]],
        scenarios=scenarios,
        num_episodes=1,
        seed=42,
        verbose=False,
    )
    report = runner.run()
    assert len(report.episodes) == 3
    for rec in report.episodes:
        assert rec.illegal_collisions == 0
        assert rec.final_state in ("RL_DOCK", "SEATED")
        assert rec.rl_dock_time_s is not None and rec.rl_dock_time_s > 0.0

    # Verify trace stiffness recording + APPROACH -> RL_DOCK handoff + PNG rendering.
    tr_h = report.traces[("horizontal_rod", "rl_vices10d", "impedance_se3")]
    assert tr_h.stiffness is not None
    assert tr_h.stiffness.shape == (len(tr_h.times), 4)
    assert np.all(np.isfinite(tr_h.stiffness))
    assert "APPROACH" in tr_h.states and "RL_DOCK" in tr_h.states

    out_png = tmp_path / "vices_trace.png"
    plot_rl_stiffness_trace(tr_h, out_png, title="Smoke VICES Trace")
    assert out_png.exists() and out_png.stat().st_size > 10_000

    # Verify configure_for_scenario automatically selects multi_pose_lsq on horizontal_payload_err!
    pol = spec.factory(scenarios[2].workpiece, scenarios[2].wrench_source)
    from eval.runner import _configure_policy_for_scenario

    _configure_policy_for_scenario(pol, scenarios[2])
    assert pol.cfg.tare_mode == "multi_pose_lsq"  # type: ignore[attr-defined]
    assert pol.cfg.expected_axial_uncertainty == pytest.approx(scenarios[2].offset_z_range)  # type: ignore[attr-defined]

    # Verify BenchmarkRunner rejects DiffIK with clear ValueError for RL policies.
    bad_runner = BenchmarkRunner(
        policies=[spec],
        controllers=[DEFAULT_CONTROLLERS["diff_ik"]],
        scenarios=[scenarios[0]],
        num_episodes=1,
        seed=42,
        verbose=False,
    )
    with pytest.raises(ValueError, match="torque"):
        bad_runner.run()


def test_runner_records_zero_illegal_on_direct_env_smoke() -> None:
    """Confirm RLResidualPolicy runs cleanly directly on AssemblyEnv with TaskImpedance."""
    wp = rod_insert()
    ctrl = TaskSpaceImpedanceController(
        TaskImpedanceConfig(damping_mode="inertia_shaped", use_active_rcc=True, nullspace="dynamic")
    )
    env = AssemblyEnv(
        controller=ctrl,
        scene_cfg=AssemblySceneConfig(actuation_mode="torque", workpiece=wp),
        seed=7,
    )
    policy = RLResidualPolicy(
        RLResidualPolicyConfig(checkpoint_path=CKPT_VICES, force_limit_n=14.0),
        controller=ctrl,
    )
    obs = env.reset(offset=(0.0, 0.0, 0.0), seed=7)
    policy.reset(obs)
    for _ in range(120):
        cmd = policy.act(obs)
        obs, info = env.step(cmd)
        if policy.is_seated:
            break
    assert info["illegal_collision_count"] == 0
    assert policy.phase in ("RL_DOCK", "SEATED")


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(quat_normalize(q1), quat_normalize(q2))))
    return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))


def _advance_to_rl_dock(policy: RLResidualPolicy, tf: TaskFrame) -> float:
    policy.reset(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=0.0))
    t = 0.0
    for _ in range(100):
        t += 0.02
        policy.act(_make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, 0.006]), tf=tf, t=t))
        if policy.phase == "RL_DOCK":
            break
    assert policy.phase == "RL_DOCK"
    return t


def test_seated_holds_actual_orientation_no_snap() -> None:
    """Blocking #1 regression: SEATED must hold actual tcp_quat (<0.01 deg), never snap to _q_target."""
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))
    policy = RLResidualPolicy(RLResidualPolicyConfig(checkpoint_path=CKPT_VICES, auto_tare=False))
    t = _advance_to_rl_dock(policy, tf)

    q_actual = tf.compose_swing_twist_tcp_quat(
        math.radians(3.0), math.radians(-1.5), math.radians(15.0)
    )
    assert _quat_angle_deg(q_actual, tf.target_tcp_quat) > 10.0

    cmd_seat = None
    for _ in range(10):
        t += 0.02
        cmd_seat = policy.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0242]),
                tf=tf,
                tcp_quat=q_actual,
                wrench_ft=np.array([0.0, 0.0, 0.8, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
        if policy.is_seated:
            break
    assert policy.is_seated is True
    assert cmd_seat is not None
    assert _quat_angle_deg(cmd_seat.quat, q_actual) < 0.01
    assert _quat_angle_deg(cmd_seat.quat, tf.target_tcp_quat) > 10.0

    # Follow-up hold ticks stay locked to actual seated orientation.
    cmd_hold = policy.act(
        _make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, -0.0242]), tf=tf, tcp_quat=q_actual, t=t + 0.02)
    )
    assert _quat_angle_deg(cmd_hold.quat, q_actual) < 0.01


def test_seated_direct_drop_with_axial_uncertainty_and_chamfer_latch() -> None:
    """Blocking #2 regression: direct-drop + unc>0 and chamfer-interior latch seat cleanly."""
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))

    # Case A: direct_dropped=True, expected_axial_uncertainty=0.002, d_rel=23.2mm (92.8% H), fn=0.6N.
    cfg_dd = RLResidualPolicyConfig(
        checkpoint_path=CKPT_VICES,
        auto_tare=False,
        hole_depth=0.025,
        expected_axial_uncertainty=0.002,
    )
    p_dd = RLResidualPolicy(cfg_dd)
    t = _advance_to_rl_dock(p_dd, tf)
    for _ in range(12):
        t += 0.02
        p_dd.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0232]),
                tf=tf,
                tcp_vel=np.zeros(6, dtype=np.float64),
                wrench_ft=np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
        if p_dd.is_seated:
            break
    assert p_dd._obs_builder.direct_dropped is True
    assert p_dd.is_seated is True

    # Case B: chamfer-interior latch (w_contact=-0.002 < -unc=0.0), d_rel=22.9mm, tip_w=-24.9mm.
    cfg_ch = RLResidualPolicyConfig(
        checkpoint_path=CKPT_VICES,
        auto_tare=False,
        hole_depth=0.025,
        expected_axial_uncertainty=0.0,
    )
    p_ch = RLResidualPolicy(cfg_ch)
    t = _advance_to_rl_dock(p_ch, tf)
    # Latch rim contact inside chamfer at w=-0.002 m (2 consecutive steps with fn > 0.9 N).
    for _ in range(2):
        t += 0.02
        p_ch.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0019]),
                tf=tf,
                wrench_ft=np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
    assert p_ch._obs_builder.w_contact is not None and p_ch._obs_builder.w_contact < 0.0
    # Wait one step to bypass the -0.002 direct-drop threshold? Verify chamfer latch itself:
    p_ch._obs_builder._direct_dropped = False
    p_ch._obs_builder._w_contact = -0.002
    p_ch._obs_builder._is_contacted = True
    for _ in range(10):
        t += 0.02
        p_ch.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.0249]),
                tf=tf,
                tcp_vel=np.zeros(6, dtype=np.float64),
                wrench_ft=np.array([0.0, 0.0, 0.8, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
        if p_ch.is_seated:
            break
    assert p_ch.is_seated is True


def test_in_bore_safety_shield_preserves_yaw_and_nonfinite_fallback() -> None:
    """Polish #1 regression: in-bore force trip holds quat; tilt trip preserves yaw; NaN goes to hover."""
    tf = TaskFrame(np.array([0.485, 0.0, 0.0005], dtype=np.float64))
    cfg = RLResidualPolicyConfig(
        checkpoint_path=CKPT_VICES,
        auto_tare=False,
        safety_force_limit_n=40.0,
        safety_force_debounce_steps=2,
        safety_tilt_rad=math.radians(15.0),
    )
    policy = RLResidualPolicy(cfg)
    t = _advance_to_rl_dock(policy, tf)

    # Simulate in-bore state (d_rel = 10 mm > 2 mm).
    policy._obs_builder._w_contact = 0.0
    policy._obs_builder._is_contacted = True
    q_in_bore = tf.compose_swing_twist_tcp_quat(
        math.radians(2.0), math.radians(1.0), math.radians(15.0)
    )
    for _ in range(2):
        t += 0.02
        cmd_f = policy.act(
            _make_dummy_obs(
                tip_pos_T=np.array([0.0, 0.0, -0.010]),
                tf=tf,
                tcp_quat=q_in_bore,
                wrench_ft=np.array([0.0, 0.0, 50.0, 0.0, 0.0, 0.0], dtype=np.float64),
                t=t,
            )
        )
    assert policy.safety_shield_trips == 1
    assert _quat_angle_deg(cmd_f.quat, q_in_bore) < 0.01

    # In-bore tilt trip: clamps swing to max_tilt while preserving 15 deg yaw twist!
    q_bad_tilt = tf.compose_swing_twist_tcp_quat(
        math.radians(22.0), 0.0, math.radians(15.0)
    )
    cmd_t = policy.act(
        _make_dummy_obs(
            tip_pos_T=np.array([0.0, 0.0, -0.010]),
            tf=tf,
            tcp_quat=q_bad_tilt,
            t=t + 0.02,
        )
    )
    assert policy.safety_shield_trips == 2
    q_tip_out = quat_normalize(quat_mul(cmd_t.quat, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)))
    q_rel = quat_mul(quat_inv(tf.quat), q_tip_out)
    q_tw = swing_twist_axis(q_rel, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    q_sw = quat_mul(q_rel, quat_inv(q_tw))
    assert math.degrees(float(np.linalg.norm(quat_to_rotvec(q_sw)))) == pytest.approx(8.0, abs=0.2)
    assert abs(math.degrees(float(quat_to_rotvec(q_tw)[2]))) == pytest.approx(15.0, abs=0.2)

    # Non-finite obs fallback commands nominal safe hover [0, 0, box_w_top].
    obs_nan = _make_dummy_obs(tip_pos_T=np.array([0.0, 0.0, -0.010]), tf=tf, t=t + 0.04)
    obs_nan.wrench_ft[0] = float("nan")
    cmd_nan = policy.act(obs_nan)
    tip_nan_T = tf.world_to_task_pos(tf.tip_pos_world(cmd_nan.pos, cmd_nan.quat, 0.035))
    assert tip_nan_T[0] == pytest.approx(0.0, abs=1e-4)
    assert tip_nan_T[1] == pytest.approx(0.0, abs=1e-4)
    assert tip_nan_T[2] == pytest.approx(policy.action_cfg.box_w_top, abs=1e-4)
