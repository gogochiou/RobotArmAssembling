"""Phase 6.1 verification suite: Gym env, SE(3) invariance, anti-hacking, DR, speedup, VecEnv."""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from controllers.base import ActionCommand
from controllers.diff_ik import DiffIKController
from controllers.math_utils import quat_mul, quat_normalize, rotvec_to_quat
from controllers.task_frame import TaskFrame
from controllers.task_impedance import TaskImpedanceConfig, TaskSpaceImpedanceController
from envs.assembly_env import AssemblyEnv
from envs.base_arm_env import Observation
from rl.domain_rand import (
    CurriculumScheduler,
    DomainRandomizer,
    EpisodeDomainParams,
    build_curriculum_stages,
    make_default_rl_controller,
)
from rl.gym_env import AssemblyGymConfig, AssemblyGymEnv, make_vec_env
from rl.obs_builder import (
    CRITIC_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
    SE3ObsConfig,
    SE3ObservationBuilder,
)
from rl.residual_action import (
    ResidualActionAdapter,
    ResidualActionConfig,
    validate_controller,
)
from rl.rewards import AssemblyRewardCalculator, RewardConfig
from sim.scene_builder import (
    HORIZONTAL_SOCKET_POS,
    HORIZONTAL_SOCKET_QUAT,
    TILTED_30_SOCKET_POS,
    TILTED_30_SOCKET_QUAT,
    AssemblySceneConfig,
)
from sim.workpieces import rod_insert


def _make_transformed_obs(
    tf: TaskFrame,
    *,
    tip_pos_T: np.ndarray,
    tip_rotvec_T: np.ndarray,
    v_tip_T: np.ndarray,
    w_tip_T: np.ndarray,
    exposed_length: float,
    t: float,
) -> Observation:
    """Synthesize an exact Task-Frame Observation mapped into world frame ``F_W``."""
    q_tip_rel = rotvec_to_quat(tip_rotvec_T)
    q_tip_W = quat_normalize(quat_mul(tf.quat, q_tip_rel))
    q_y_pi = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    q_tcp_W = quat_normalize(quat_mul(q_tip_W, q_y_pi))

    p_tip_W = tf.task_to_world_pos(tip_pos_T)
    p_tcp_W = tf.tip_pivot_tcp_pos(tip_pos_T, q_tcp_W, exposed_length)

    v_lin_tip_W = tf.task_to_world_vec(v_tip_T[:3])
    omega_W = tf.task_to_world_vec(v_tip_T[3:])
    r_W = p_tip_W - p_tcp_W
    v_tcp_W = v_lin_tip_W - np.cross(omega_W, r_W)
    tcp_vel_W = np.concatenate([v_tcp_W, omega_W])

    f_tip_W = tf.task_to_world_vec(w_tip_T[:3])
    tau_tip_W = tf.task_to_world_vec(w_tip_T[3:])
    tau_tcp_W = tau_tip_W + np.cross(r_W, f_tip_W)
    wrench_tcp_W = np.concatenate([f_tip_W, tau_tcp_W])

    return Observation(
        q=np.zeros(7, dtype=np.float64),
        dq=np.zeros(7, dtype=np.float64),
        tau_measured=np.zeros(7, dtype=np.float64),
        tcp_pos=p_tcp_W,
        tcp_quat=q_tcp_W,
        tcp_vel=tcp_vel_W,
        wrench_ft=wrench_tcp_W,
        wrench_jac=wrench_tcp_W.copy(),
        nominal_hole_pos=tf.pos,
        nominal_hole_quat=tf.quat,
        time=t,
    )


@pytest.mark.parametrize("action_mode", ["pose6d", "vices10d"])
def test_gym_check_env(action_mode: str) -> None:
    cfg = AssemblyGymConfig(
        action_mode=action_mode,  # type: ignore[arg-type]
        curriculum_profile="rod_only",
        initial_stage=0,
        fixed_workpiece_kind="rod_chamf",
        max_episode_steps=40,
        include_privileged=True,
    )
    env = AssemblyGymEnv(cfg)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_se3_invariance_vertical_horizontal_tilted() -> None:
    exposed_len = 0.035
    hole_depth = 0.025
    frames = {
        "vertical": TaskFrame(np.array([0.485, 0.0, 0.0605]), np.array([1.0, 0.0, 0.0, 0.0])),
        "horizontal": TaskFrame(np.array(HORIZONTAL_SOCKET_POS), np.array(HORIZONTAL_SOCKET_QUAT)),
        "tilted30": TaskFrame(np.array(TILTED_30_SOCKET_POS), np.array(TILTED_30_SOCKET_QUAT)),
    }

    # Identical relative trajectory across 5 steps (hover -> rim contact latch -> slip/tilt).
    steps = [
        (np.array([0.001, -0.002, 0.006]), np.array([0.01, -0.02, 0.05]), np.array([0.0, 0.0, -0.002, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        (np.array([0.0012, -0.0018, 0.0015]), np.array([0.015, -0.015, 0.06]), np.array([0.001, 0.001, -0.003, 0.01, -0.01, 0.02]), np.array([0.5, -0.3, 1.4, 0.01, -0.02, 0.005])),
        (np.array([0.0013, -0.0015, 0.0005]), np.array([0.020, -0.010, 0.08]), np.array([0.002, 0.000, -0.001, 0.02, 0.01, 0.04]), np.array([1.2, -0.8, 2.6, 0.03, -0.04, 0.012])),
        (np.array([0.0005, -0.0006, -0.003]), np.array([0.012, -0.005, 0.04]), np.array([-0.003, 0.002, -0.005, -0.01, 0.01, -0.02]), np.array([-0.6, 0.4, 1.8, -0.02, 0.01, -0.008])),
        (np.array([0.0002, -0.0002, -0.008]), np.array([0.005, 0.002, 0.01]), np.array([-0.001, 0.001, -0.004, 0.0, 0.0, 0.0]), np.array([0.2, 0.1, 1.1, 0.005, -0.005, 0.002])),
    ]
    actions = [
        np.array([0.2, -0.1, 0.3, 0.1, -0.2, 0.4, 0.2, -0.3, 0.1, -0.1]),
        np.array([-0.1, 0.3, -0.2, 0.0, 0.2, -0.1, 0.5, 0.1, -0.4, 0.3]),
        np.array([0.4, 0.0, 0.1, -0.3, 0.1, 0.2, -0.2, 0.4, 0.2, -0.5]),
        np.array([0.0, -0.2, 0.5, 0.2, -0.1, 0.0, 0.1, -0.2, 0.0, 0.2]),
    ]

    results: dict[str, list[dict[str, np.ndarray]]] = {}
    for name, tf in frames.items():
        builder = SE3ObservationBuilder(SE3ObsConfig(include_privileged=False))
        adapter = ResidualActionAdapter(
            ResidualActionConfig(action_mode="vices10d", exposed_length=exposed_len, hole_depth=hole_depth)
        )
        p0, r0, v0, w0 = steps[0]
        obs0 = _make_transformed_obs(tf, tip_pos_T=p0, tip_rotvec_T=r0, v_tip_T=v0, w_tip_T=w0, exposed_length=exposed_len, t=0.0)
        q_tip0 = quat_normalize(quat_mul(tf.quat, rotvec_to_quat(r0)))
        adapter.reset(tf, p0, q_tip0, exposed_length=exposed_len, hole_depth=hole_depth)
        out_seq = [
            builder.reset(
                obs0,
                tf,
                exposed_length=exposed_len,
                hole_depth=hole_depth,
                symmetry=2,
                force_limit_n=14.0,
                spring_deflection_T=adapter.spring_deflection_task(p0, q_tip0),
                eff_log_k_norm=adapter.eff_log_k_norm,
                prev_action=np.zeros(10),
            )
        ]
        for k, (a, st) in enumerate(zip(actions, steps[1:], strict=True), start=1):
            pk, rk, vk, wk = st
            _, a_pad = adapter.apply(a, pk, d_rel=builder.d_rel, dt=0.02)
            obsk = _make_transformed_obs(tf, tip_pos_T=pk, tip_rotvec_T=rk, v_tip_T=vk, w_tip_T=wk, exposed_length=exposed_len, t=0.02 * k)
            q_tipk = quat_normalize(quat_mul(tf.quat, rotvec_to_quat(rk)))
            out_seq.append(
                builder.build(
                    obsk,
                    tf,
                    exposed_length=exposed_len,
                    hole_depth=hole_depth,
                    symmetry=2,
                    force_limit_n=14.0,
                    spring_deflection_T=adapter.spring_deflection_task(pk, q_tipk),
                    eff_log_k_norm=adapter.eff_log_k_norm,
                    prev_action=a_pad,
                )
            )
        results[name] = out_seq

    for target in ("horizontal", "tilted30"):
        for k in range(len(steps)):
            diff_state = float(np.max(np.abs(results["vertical"][k]["state"] - results[target][k]["state"])))
            diff_hist = float(np.max(np.abs(results["vertical"][k]["history"] - results[target][k]["history"])))
            assert diff_state < 1e-4, f"{target} step {k} state diff={diff_state}"
            assert diff_hist < 1e-4, f"{target} step {k} history diff={diff_hist}"
            assert "critic" not in results[target][k]


@pytest.mark.parametrize("action_mode", ["pose6d", "vices10d"])
def test_zero_action_zero_offset_inserts_softly(action_mode: str) -> None:
    cfg = AssemblyGymConfig(
        action_mode=action_mode,  # type: ignore[arg-type]
        curriculum_profile="rod_only",
        initial_stage=0,
        fixed_workpiece_kind="rod_chamf",
        fixed_offset=(0.0, 0.0, 0.0),
        randomize_domain=False,
        hover_clearance_range=(0.006, 0.006),
        hover_lateral_jitter=0.0,
        hover_tilt_jitter=0.0,
        max_episode_steps=700,
    )
    env = AssemblyGymEnv(cfg)
    try:
        obs, _ = env.reset(seed=123)
        assert obs["state"].shape == (STATE_DIM,)
        assert obs["history"].shape == (HISTORY_LEN, HISTORY_DIM)
        assert obs["critic"].shape == (CRITIC_DIM,)

        zero_a = np.zeros(env.action_space.shape, dtype=np.float32)
        terminated = False
        truncated = False
        peak_500 = 0.0
        touchdown_peak = 0.0
        steps = 0
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(zero_a)
            steps += 1
            peak_500 = max(peak_500, float(info["step_peak_contact_force"]))
            if float(info["insertion_depth"]) < 0.005:
                touchdown_peak = max(touchdown_peak, float(info["step_peak_contact_force"]))

        assert terminated and not truncated, f"Expected clean seat, got term={terminated}, trunc={truncated}, depth={info['insertion_depth']}"
        assert info["is_success"] is True
        assert touchdown_peak < 12.0, f"Touchdown 500Hz peak too high: {touchdown_peak:.2f} N"
        print(f"[zero_action:{action_mode}] seated in {steps} steps ({steps*0.02:.2f}s), touchdown_pk={touchdown_peak:.2f}N, ep_pk={peak_500:.2f}N")

        # Also verify solid rim touchdown peak (offset=3mm) stays < 12 N (target < 10 N).
        env.reset(seed=123, options={"offset": (0.003, 0.0, 0.0)})
        rim_peak = 0.0
        for _ in range(250):
            _, _, _, _, info_rim = env.step(zero_a)
            rim_peak = max(rim_peak, float(info_rim["step_peak_contact_force"]))
        assert 0.5 < rim_peak < 12.0, f"Expected gentle rim touchdown in (0.5, 12) N, got {rim_peak:.2f} N"
        print(f"[zero_action:{action_mode}] rim_touchdown_pk={rim_peak:.2f}N")
    finally:
        env.close()


def _synthetic_info(
    depth: float,
    hole_depth: float = 0.025,
    lateral: float = 0.0,
    tilt_rad: float = 0.0,
    yaw_rad: float = 0.0,
    step_peak: float = 0.0,
    rms_force: float = 0.0,
    illegal: int = 0,
) -> dict[str, object]:
    return {
        "tip_in_mouth": np.array([lateral, 0.0, -depth], dtype=np.float64),
        "insertion_depth": depth,
        "lateral_error": lateral,
        "tilt_error_rad": tilt_rad,
        "yaw_error_rad": yaw_rad,
        "step_peak_contact_force": step_peak,
        "contact_force_norm": rms_force,
        "illegal_collision_count": illegal,
    }


@pytest.mark.parametrize("symmetry", [0, 2])
def test_anti_hacking_seat_beats_hover_94pct(symmetry: int) -> None:
    hole_depth = 0.025
    zero_a = np.zeros(10, dtype=np.float64)
    gamma = RewardConfig().gamma

    # Trajectory A: approach from hover (-0.006) -> 94% at t=60 -> finish seat at t=80.
    calc_a = AssemblyRewardCalculator()
    calc_a.reset(_synthetic_info(depth=-0.006), hole_depth=hole_depth, symmetry=symmetry)
    g_seat = 0.0
    for t in range(1, 81):
        if t <= 60:
            d = -0.006 + (0.94 * hole_depth + 0.006) * (t / 60.0)
        else:
            d = 0.94 * hole_depth + (0.06 * hole_depth) * ((t - 60) / 20.0)
        r, _ = calc_a.compute(
            _synthetic_info(depth=d),
            zero_a,
            hole_depth=hole_depth,
            symmetry=symmetry,
            clearance=0.000507,
            chamfer_sum=0.0015,
            force_limit_n=14.0,
            is_success=(t == 80),
        )
        g_seat += (gamma ** (t - 1)) * r

    # Trajectory B: identical approach to 94% at t=60, then hover at 94% until t=300!
    calc_b = AssemblyRewardCalculator()
    calc_b.reset(_synthetic_info(depth=-0.006), hole_depth=hole_depth, symmetry=symmetry)
    g_hover = 0.0
    for t in range(1, 301):
        if t <= 60:
            d = -0.006 + (0.94 * hole_depth + 0.006) * (t / 60.0)
        else:
            d = 0.94 * hole_depth
        r, _ = calc_b.compute(
            _synthetic_info(depth=d),
            zero_a,
            hole_depth=hole_depth,
            symmetry=symmetry,
            clearance=0.000507,
            chamfer_sum=0.0015,
            force_limit_n=14.0,
            is_success=False,
        )
        g_hover += (gamma ** (t - 1)) * r

    margin = g_seat - g_hover
    assert margin > 50.0, f"sym={symmetry}: seat@80={g_seat:.2f}, hover94%@300={g_hover:.2f}, margin={margin:.2f}"


def test_anti_hacking_oscillation_cycle_nonpositive() -> None:
    cfg = RewardConfig()
    calc = AssemblyRewardCalculator(cfg)
    s0 = _synthetic_info(depth=0.005)
    cycle = [
        _synthetic_info(depth=0.015),
        _synthetic_info(depth=0.020),
        _synthetic_info(depth=0.010),
        _synthetic_info(depth=0.005),
    ]
    calc.reset(s0, hole_depth=0.025, symmetry=0)
    disc_prog_sum = 0.0
    for k, st in enumerate(cycle):
        _, terms = calc.compute(
            st,
            np.zeros(10),
            hole_depth=0.025,
            symmetry=0,
            clearance=0.000507,
            chamfer_sum=0.0015,
            force_limit_n=14.0,
            is_success=False,
        )
        disc_prog_sum += (cfg.gamma ** k) * terms["prog"]
    assert disc_prog_sum <= 0.0
    assert disc_prog_sum < -1e-3  # strictly negative since Phi(s0) > 0 and gamma < 1


def test_rect_yaw_and_forge_force_monotonicity() -> None:
    # Rectangular Yaw monotonicity: 0 deg > 8 deg > 15 deg.
    yaw_vals = []
    for deg in (0.0, 8.0, 15.0):
        calc = AssemblyRewardCalculator()
        info = _synthetic_info(depth=0.010, yaw_rad=math.radians(deg))
        calc.reset(info, hole_depth=0.025, symmetry=2)
        _, terms = calc.compute(
            info,
            np.zeros(10),
            hole_depth=0.025,
            symmetry=2,
            clearance=0.000507,
            chamfer_sum=0.0015,
            force_limit_n=14.0,
            is_success=False,
        )
        yaw_vals.append(terms["yaw"] + terms["phi"])
    assert yaw_vals[0] > yaw_vals[1] > yaw_vals[2]

    # FORGE 500 Hz force penalty: 0 below F_limit, strictly quadratic above F_limit.
    f_lim = 12.0
    penalties = []
    for fp in (0.0, 6.0, 12.0, 16.0, 20.0):
        calc = AssemblyRewardCalculator()
        info = _synthetic_info(depth=0.005, step_peak=fp)
        calc.reset(info, hole_depth=0.025, symmetry=0)
        _, terms = calc.compute(
            info,
            np.zeros(10),
            hole_depth=0.025,
            symmetry=0,
            clearance=0.000507,
            chamfer_sum=0.0015,
            force_limit_n=f_lim,
            is_success=False,
        )
        penalties.append(terms["force_peak"])
    assert penalties[0] == 0.0 and penalties[1] == 0.0 and penalties[2] == 0.0
    assert penalties[3] < 0.0 and penalties[4] < penalties[3]
    # Quadratic ratio: ((20-12)/(16-12))^2 = 4.0 exactly.
    assert math.isclose(penalties[4] / penalties[3], 4.0, rel_tol=1e-9)


def test_passive_vices_lpf_bounds_and_diffik_rejection() -> None:
    # DiffIK rejection.
    with pytest.raises(ValueError, match="torque"):
        validate_controller(DiffIKController())
    with pytest.raises(ValueError, match="torque"):
        AssemblyGymEnv(
            AssemblyGymConfig(
                fixed_workpiece_kind="rod_chamf",
                controller_factory=DiffIKController,
            )
        )

    # Passive VICES log-LPF smoothing & strict bounds.
    tf = TaskFrame(np.array([0.485, 0.0, 0.0605]), np.array([1.0, 0.0, 0.0, 0.0]))
    adapter = ResidualActionAdapter(ResidualActionConfig(action_mode="vices10d", stiffness_lpf_alpha=0.30))
    q_tip0 = tf.quat
    adapter.reset(tf, np.array([0.0, 0.0, 0.006]), q_tip0)
    k_base = adapter.k_base_4d.copy()

    # Step +1.0 max stiffness: single step moves only 30% in log space (smooth, passive).
    a_hi = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    cmd1, _ = adapter.apply(a_hi, np.array([0.0, 0.0, 0.006]), d_rel=0.0)
    k1 = adapter.eff_stiffness_4d
    assert np.all(k1 > k_base)
    assert np.all(k1 < np.array([1000.0, 1100.0, 65.0, 55.0]))
    assert np.allclose(adapter.eff_log_k_norm, 0.30, atol=1e-6)
    assert cmd1.compliance_offset_local is not None
    assert cmd1.task_quat is not None

    # Many steps converge smoothly inside bounds.
    for _ in range(50):
        adapter.apply(a_hi, np.array([0.0, 0.0, 0.006]), d_rel=0.0)
    assert np.allclose(adapter.eff_stiffness_4d, [1000.0, 1100.0, 65.0, 55.0], rtol=1e-3)
    assert np.all(adapter.eff_log_k_norm <= 1.0 + 1e-9)

    a_lo = np.array([0, 0, 0, 0, 0, 0, -1, -1, -1, -1], dtype=np.float64)
    for _ in range(50):
        adapter.apply(a_lo, np.array([0.0, 0.0, 0.006]), d_rel=0.0)
    assert np.allclose(adapter.eff_stiffness_4d, [150.0, 300.0, 18.0, 18.0], rtol=1e-3)
    assert np.all(adapter.eff_log_k_norm >= -1.0 - 1e-9)


def test_contact_latch_debounce_direct_drop_and_no_vision_isolation() -> None:
    tf = TaskFrame(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    builder = SE3ObservationBuilder(SE3ObsConfig(include_privileged=False))

    # 1. Noise debounce: single spike fn=1.2 then 0.0 must NOT latch!
    obs0 = _make_transformed_obs(
        tf,
        tip_pos_T=np.array([0.0, 0.0, 0.005]),
        tip_rotvec_T=np.zeros(3),
        v_tip_T=np.zeros(6),
        w_tip_T=np.zeros(6),
        exposed_length=0.035,
        t=0.0,
    )
    out0 = builder.reset(
        obs0, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
    )
    assert set(out0.keys()) == {"state", "history"}

    obs_spike = _make_transformed_obs(
        tf,
        tip_pos_T=np.array([0.0, 0.0, 0.0002]),
        tip_rotvec_T=np.zeros(3),
        v_tip_T=np.zeros(6),
        w_tip_T=np.array([0.0, 0.0, 1.2, 0.0, 0.0, 0.0]),
        exposed_length=0.035,
        t=0.02,
    )
    builder.build(
        obs_spike, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
    )
    assert not builder.is_contacted

    obs_drop0 = _make_transformed_obs(
        tf,
        tip_pos_T=np.array([0.0, 0.0, 0.0002]),
        tip_rotvec_T=np.zeros(3),
        v_tip_T=np.zeros(6),
        w_tip_T=np.array([0.0, 0.0, 0.2, 0.0, 0.0, 0.0]),
        exposed_length=0.035,
        t=0.04,
    )
    builder.build(
        obs_drop0, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
    )
    assert not builder.is_contacted

    # Two consecutive fn > 0.9 above -(0.000 + 0.002) -> MUST latch rim height!
    builder.build(
        obs_spike, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
    )
    assert not builder.is_contacted
    builder.build(
        obs_spike, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
    )
    assert builder.is_contacted
    assert math.isclose(builder.w_contact or 0.0, 0.0002, abs_tol=1e-9)

    # 2. Direct drop below -(uncertainty + 0.002) sets w_contact=0.0 even under bottom force!
    builder.reset(
        obs0, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
        expected_axial_uncertainty=0.002,
    )
    obs_deep = _make_transformed_obs(
        tf,
        tip_pos_T=np.array([0.0, 0.0, -0.006]),
        tip_rotvec_T=np.zeros(3),
        v_tip_T=np.zeros(6),
        w_tip_T=np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0]),
        exposed_length=0.035,
        t=0.02,
    )
    builder.build(
        obs_deep, tf, exposed_length=0.035, hole_depth=0.025, symmetry=0,
        force_limit_n=14.0, spring_deflection_T=np.zeros(6), eff_log_k_norm=np.zeros(4),
        expected_axial_uncertainty=0.002,
    )
    assert builder.direct_dropped is True
    assert builder.is_contacted is False
    assert builder.w_contact is not None and math.isclose(builder.w_contact, 0.0, abs_tol=1e-9)
    assert math.isclose(builder.d_rel, 0.006, abs_tol=1e-9)

    # 3. AssemblyGymEnv strict no-vision isolation.
    env = AssemblyGymEnv(
        AssemblyGymConfig(
            fixed_workpiece_kind="rod_chamf",
            include_privileged=False,
            max_episode_steps=10,
        )
    )
    try:
        obs, _ = env.reset(seed=7)
        assert set(obs.keys()) == {"state", "history"}
        assert set(env.observation_space.spaces.keys()) == {"state", "history"}  # type: ignore[attr-defined]
    finally:
        env.close()


def test_domain_rand_friction_physics_and_curriculum() -> None:
    # Verify simultaneous peg+socket friction update physically drops sliding |f_uv|/f_n to ~0.30!
    dr = DomainRandomizer()
    ratios: dict[float, float] = {}
    for mu in (0.30, 0.85):
        env = AssemblyEnv(
            controller=make_default_rl_controller(inertia_update_stride=5),
            scene_cfg=AssemblySceneConfig(
                actuation_mode="torque",
                workpiece=rod_insert(clearance=0.000507, friction=0.75),
            ),
        )
        params = EpisodeDomainParams(
            workpiece_kind="rod_chamf",
            offset_6d=np.array([0.0, 0.015, 0.0, 0.0, 0.0, 0.0]),  # slide on flat rim far from hole
            friction=mu,
            solref_timeconst=0.005,
            stiffness_scale=np.ones(4),
            residual_bias_W=np.zeros(6),
            force_noise_std=0.0,
            torque_noise_std=0.0,
            force_limit_n=15.0,
            expected_axial_uncertainty=0.0,
        )
        gids = dr.apply_to_model(env.model, params, cache_key="rod_chamf")
        assert len(gids) >= 10
        assert all(math.isclose(float(env.model.geom_friction[g, 0]), mu, abs_tol=1e-9) for g in gids)

        tf = TaskFrame(env.nominal_hole_pos, env.nominal_hole_quat)
        obs = env.reset(offset=params.offset_6d)
        p_tip_T = tf.world_to_task_pos(tf.tip_pos_world(obs.tcp_pos, obs.tcp_quat, env.workpiece.exposed_length))
        # Press gently down onto socket face, then slide laterally along +u at steady speed.
        samples = []
        target_tip = p_tip_T.copy()
        for k in range(140):
            if k < 45:
                target_tip[2] -= 0.0011
            else:
                target_tip[0] += 0.00010
            cmd = ActionCommand(
                mode="pose",
                pos=tf.tip_pivot_tcp_pos(target_tip, tf.target_tcp_quat, env.workpiece.exposed_length),
                quat=tf.target_tcp_quat,
                stiffness=np.array([700.0, 700.0, 700.0, 45.0, 45.0, 45.0]),
                task_quat=tf.quat,
                compliance_offset_local=np.array([0.0, 0.0, env.workpiece.exposed_length]),
            )
            obs, _ = env.step(cmd)
            if k >= 95:
                w_tip_T = tf.wrench_world_tcp_to_tip_task(obs.wrench_ft, obs.tcp_quat, env.workpiece.exposed_length)
                fn = float(w_tip_T[2])
                if fn > 1.0:
                    samples.append(math.hypot(float(w_tip_T[0]), float(w_tip_T[1])) / fn)
        assert len(samples) >= 20, f"Insufficient sliding samples for mu={mu}"
        ratios[mu] = float(np.median(samples))

    print(f"[friction_check] measured |f_uv|/f_n: mu=0.30 -> {ratios[0.30]:.3f}, mu=0.85 -> {ratios[0.85]:.3f}")
    assert 0.22 <= ratios[0.30] <= 0.38, f"Expected ~0.30, got {ratios[0.30]:.3f}"
    assert 0.72 <= ratios[0.85] <= 0.96, f"Expected ~0.85, got {ratios[0.85]:.3f}"

    # Verify CurriculumScheduler promotion logic for both profiles.
    for prof in ("rod_only", "generalist"):
        stages = build_curriculum_stages(prof)  # type: ignore[arg-type]
        assert len(stages) == 4
        sched = CurriculumScheduler(profile=prof, initial_stage=0)  # type: ignore[arg-type]
        for _ in range(99):
            assert not sched.record_episode(True)
        assert sched.record_episode(True) is True
        assert sched.stage == 1


def test_speedup_stride_and_single_pass_parity() -> None:
    # Verify _inspect_contacts() exact parity with original two-pass helpers.
    env_p = AssemblyEnv(controller=make_default_rl_controller(inertia_update_stride=1))
    obs = env_p.reset(offset=(0.002, 0.0, 0.0))
    tf = TaskFrame(env_p.nominal_hole_pos, env_p.nominal_hole_quat)
    p_tip = tf.world_to_task_pos(tf.tip_pos_world(obs.tcp_pos, obs.tcp_quat, env_p.workpiece.exposed_length))
    for _ in range(35):
        p_tip[2] -= 0.0012
        cmd = ActionCommand(
            mode="pose",
            pos=tf.tip_pivot_tcp_pos(p_tip, tf.target_tcp_quat, env_p.workpiece.exposed_length),
            quat=tf.target_tcp_quat,
            task_quat=tf.quat,
            compliance_offset_local=np.array([0.0, 0.0, env_p.workpiece.exposed_length]),
        )
        env_p.step(cmd)
        f_single, c_single = env_p._inspect_contacts()
        f_orig = env_p._compute_contact_force_norm()
        c_orig = env_p._count_illegal_collisions()
        assert math.isclose(f_single, f_orig, abs_tol=1e-12)
        assert c_single == c_orig

    # Benchmark heavy contact rod + impedance_se3 at stride=1 vs stride=5.
    timings: dict[int, float] = {}
    for stride in (1, 5):
        env_b = AssemblyEnv(
            controller=TaskSpaceImpedanceController(
                TaskImpedanceConfig(
                    damping_mode="inertia_shaped",
                    use_active_rcc=True,
                    nullspace="dynamic",
                    joint_limit_avoidance_kp=5.0,
                    inertia_update_stride=stride,
                )
            )
        )
        obs = env_b.reset(offset=(0.004, 0.002, 0.0))
        tf = TaskFrame(env_b.nominal_hole_pos, env_b.nominal_hole_quat)
        p_tip = tf.world_to_task_pos(tf.tip_pos_world(obs.tcp_pos, obs.tcp_quat, env_b.workpiece.exposed_length))
        # Engage solid rim contact before timing.
        for _ in range(55):
            p_tip[2] -= 0.0010
            cmd = ActionCommand(
                mode="pose",
                pos=tf.tip_pivot_tcp_pos(p_tip, tf.target_tcp_quat, env_b.workpiece.exposed_length),
                quat=tf.target_tcp_quat,
                task_quat=tf.quat,
                compliance_offset_local=np.array([0.0, 0.0, env_b.workpiece.exposed_length]),
            )
            env_b.step(cmd)
        n_steps = 120
        t0 = time.perf_counter()
        for k in range(n_steps):
            p_tip[0] = 0.004 * math.cos(0.08 * k)
            cmd = ActionCommand(
                mode="pose",
                pos=tf.tip_pivot_tcp_pos(p_tip, tf.target_tcp_quat, env_b.workpiece.exposed_length),
                quat=tf.target_tcp_quat,
                task_quat=tf.quat,
                compliance_offset_local=np.array([0.0, 0.0, env_b.workpiece.exposed_length]),
            )
            env_b.step(cmd)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        timings[stride] = elapsed_ms

    speedup = timings[1] / timings[5]
    print(f"[speedup] stride=1: {timings[1]:.3f} ms/step, stride=5: {timings[5]:.3f} ms/step, speedup={speedup:.2f}x")
    assert speedup > 1.25, f"Expected meaningful speedup, got {speedup:.2f}x"


def test_subproc_vec_env_4_workers_spawn() -> None:
    cfg = AssemblyGymConfig(
        action_mode="vices10d",
        curriculum_profile="generalist",
        initial_stage=0,
        max_episode_steps=20,  # trigger truncation cleanly to test final_observation!
        include_privileged=True,
    )
    vec = make_vec_env(num_envs=4, cfg=cfg, seed=100)
    try:
        obs, infos = vec.reset(seed=100)
        assert obs["state"].shape == (4, STATE_DIM)
        assert obs["history"].shape == (4, HISTORY_LEN, HISTORY_DIM)
        assert obs["critic"].shape == (4, CRITIC_DIM)
        assert len(infos) == 4

        vec.set_curriculum_stage(2)

        zero_actions = np.zeros((4, 10), dtype=np.float32)
        t0 = time.perf_counter()
        n_iters = 25
        saw_trunc = False
        for _ in range(n_iters):
            obs, rewards, terms, truncs, infos = vec.step(zero_actions)
            assert obs["state"].shape == (4, STATE_DIM)
            assert rewards.shape == (4,)
            assert terms.shape == (4,) and truncs.shape == (4,)
            for i in range(4):
                assert infos[i]["stage"] == 2
                if truncs[i]:
                    saw_trunc = True
                    assert not terms[i]
                    assert "final_observation" in infos[i]
                    assert "episode" in infos[i]
                    assert infos[i]["final_observation"]["state"].shape == (STATE_DIM,)
        elapsed = time.perf_counter() - t0
        sps = (4 * n_iters) / max(elapsed, 1e-6)
        print(f"[vec_env_4] {4*n_iters} env steps in {elapsed:.3f}s -> {sps:.1f} steps/s")
        assert saw_trunc, "Expected truncation at max_episode_steps=20"
    finally:
        vec.close()
