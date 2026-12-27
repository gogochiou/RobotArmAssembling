"""Phase 5.3 verification tests: coordinate-free 6D policies, calibration, wedging recovery, and TiltAlign."""

from __future__ import annotations

import math

import numpy as np
import pytest

from controllers import quat_to_mat
from controllers.math_utils import quat_error_rotvec, quat_mul, quat_normalize, rotvec_to_quat
from envs import AssemblyEnv, Observation
from eval import (
    DEFAULT_CONTROLLERS,
    DEFAULT_POLICIES,
    BenchmarkRunner,
    ScenarioConfig,
    resolve_scenarios,
)
from eval.runner import _configure_policy_for_scenario, generate_offsets
from policies import (
    AdmittanceDockingConfig,
    AdmittanceDockingPolicy,
    SpiralSearchPolicy,
    TiltAndAlignConfig,
    TiltAndAlignPolicy,
    build_gravity_bias_regressor,
)
from sim import (
    HORIZONTAL_HOME_QPOS,
    HORIZONTAL_SOCKET_POS,
    HORIZONTAL_SOCKET_QUAT,
    AssemblySceneConfig,
    SensorNoiseConfig,
    rod_insert,
)


def _make_env_for_scenario(
    scenario: ScenarioConfig,
    ctrl_name: str,
    *,
    noise_cfg: SensorNoiseConfig | None = None,
    seed: int = 42,
) -> AssemblyEnv:
    ctrl = DEFAULT_CONTROLLERS[ctrl_name].factory()
    scene_kwargs: dict[str, object] = {
        "actuation_mode": ctrl.actuation_mode,
        "workpiece": scenario.workpiece,
        "disable_arm_collisions": scenario.disable_arm_collisions,
        "initial_qpos": scenario.initial_qpos,
    }
    if scenario.nominal_socket_pos is not None:
        scene_kwargs["nominal_socket_pos"] = scenario.nominal_socket_pos
    if scenario.nominal_socket_quat is not None:
        scene_kwargs["nominal_socket_quat"] = scenario.nominal_socket_quat
    return AssemblyEnv(
        controller=ctrl,
        scene_cfg=AssemblySceneConfig(**scene_kwargs),  # type: ignore[arg-type]
        noise_cfg=scenario.noise_cfg if noise_cfg is None else noise_cfg,
        offset_xy_range=scenario.offset_xy_range,
        offset_yaw_range=scenario.offset_yaw_range,
        offset_z_range=scenario.offset_z_range,
        offset_tilt_range=scenario.offset_tilt_range,
        seed=seed,
    )


def _run_episode(
    env: AssemblyEnv,
    policy: object,
    offset: tuple[float, ...],
    *,
    seed: int,
    max_duration_s: float = 55.0,
) -> tuple[Observation, dict[str, object]]:
    obs = env.reset(offset=offset, seed=seed)
    policy.reset(obs)  # type: ignore[attr-defined]
    max_steps = int(round(max_duration_s / env.dt))
    info: dict[str, object] = {}
    for _ in range(max_steps):
        cmd = policy.act(obs)  # type: ignore[attr-defined]
        obs, info = env.step(cmd)
        if bool(info["is_inserted"]) and bool(getattr(policy, "is_seated", False)):
            break
    return obs, info


def test_build_gravity_bias_regressor_matches_sensor_eq26() -> None:
    """Verify exact 10-parameter linear regressor eq. (2.6) and noiseless multi_pose_lsq accuracy."""
    noise_cfg = SensorNoiseConfig(
        lpf_alpha=1.0,
        force_noise_std=0.0,
        torque_noise_std=0.0,
        force_bias_range=0.6,
        torque_bias_range=0.008,
        bias_frame="sensor",
        payload_mass_error_range=0.05,
        payload_com_error_range=0.015,
    )
    wp = rod_insert(clearance=0.000507)
    sc = ScenarioConfig(
        name="lsq_accuracy",
        description="Noiseless horizontal payload + sensor bias test",
        workpiece=wp,
        nominal_socket_pos=HORIZONTAL_SOCKET_POS,
        nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
        initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
        disable_arm_collisions=False,
        offset_xy_range=0.004,
        offset_tilt_range=math.radians(2.0),
        noise_cfg=noise_cfg,
    )
    env = _make_env_for_scenario(sc, "impedance_se3", seed=123)
    obs = env.reset(offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), seed=123)

    policy_lsq = AdmittanceDockingPolicy(
        AdmittanceDockingConfig(
            peg_exposed_length=wp.exposed_length,
            hole_depth=wp.hole_depth,
            tare_mode="multi_pose_lsq",
            wrench_lpf_alpha=1.0,
        )
    )
    policy_lsq.reset(obs)

    # Also track a static world-frame tare baseline at the initial hover pose.
    static_bias = obs.wrench_ft.copy()
    q_init = obs.tcp_quat.copy()

    # Step through APPROACH until 3-pose LSQ calibration completes.
    max_steps = int(round(10.0 / env.dt))
    for _ in range(max_steps):
        cmd = policy_lsq.act(obs)
        obs, _ = env.step(cmd)
        if policy_lsq.cal_theta is not None:
            break

    assert policy_lsq.cal_theta is not None, "multi_pose_lsq failed to finalize calibration"
    dm_est = float(policy_lsq.cal_theta[6])
    dm_true = float(env.sensors.payload_mass_error)
    assert abs(dm_est - dm_true) < 2e-3, f"dm_est={dm_est:.6f}, dm_true={dm_true:.6f}"

    # Verify rotated free-space residual at a brand-new wrist orientation (+18 deg about world X+Y).
    q_check = quat_normalize(
        quat_mul(rotvec_to_quat(np.array([math.radians(15.0), math.radians(10.0), 0.0])), q_init)
    )
    p_check = env._nominal_hole_pos + quat_to_mat(sc.nominal_socket_quat)[:, 2] * (
        wp.exposed_length + 0.030
    )
    for _ in range(35):
        obs, _ = env.step(_pose_cmd(p_check, q_check, sc.nominal_socket_quat))
    R_F = quat_to_mat(obs.tcp_quat)
    pred_err = build_gravity_bias_regressor(R_F) @ policy_lsq.cal_theta
    lsq_res_f = float(np.linalg.norm(obs.wrench_ft[:3] - pred_err[:3]))
    static_res_f = float(np.linalg.norm(obs.wrench_ft[:3] - static_bias[:3]))
    assert lsq_res_f < 0.05, f"LSQ rotated force residual too large: {lsq_res_f:.4f} N"
    assert static_res_f > 5.0 * lsq_res_f, (
        f"Expected static world tare to drift noticeably vs LSQ: "
        f"static={static_res_f:.4f} N, lsq={lsq_res_f:.4f} N"
    )


def _pose_cmd(pos: np.ndarray, quat: np.ndarray, task_quat: tuple[float, ...]) -> object:
    from controllers.base import ActionCommand

    return ActionCommand(
        mode="pose",
        pos=pos,
        quat=quat,
        stiffness=np.array([800.0, 800.0, 800.0, 50.0, 50.0, 50.0], dtype=np.float64),
        task_quat=np.asarray(task_quat, dtype=np.float64),
    )


def test_horizontal_payload_err_closed_loop_vs_static_tare() -> None:
    """Verify multi_pose_lsq succeeds on horizontal_payload_err with much lower residual than static tare."""
    sc = resolve_scenarios("horizontal_payload_err")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, "impedance_se3", seed=42)

    successes = 0
    dm_errs: list[float] = []
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["admittance"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        assert isinstance(policy, AdmittanceDockingPolicy)
        assert policy.cfg.tare_mode == "multi_pose_lsq"
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=55.0)
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1
        assert policy.cal_theta is not None
        dm_errs.append(abs(float(policy.cal_theta[6]) - float(env.sensors.payload_mass_error)))
    assert successes >= 5, f"horizontal_payload_err LSQ successes={successes}/6"
    # Under realistic sigma_f=0.15 N noise and regressor cond~82.7, Cramér-Rao dm error is ~0.01-0.03 kg.
    assert float(np.mean(dm_errs)) < 0.015 and max(dm_errs) < 0.035, (
        f"Unexpectedly large noisy dm errors: {dm_errs}"
    )

    # Verify static world tare incurs severe bias drift when rotated during payload error episode.
    env_static = _make_env_for_scenario(sc, "impedance_se3", seed=42)
    obs = env_static.reset(offset=offs[0], seed=42)
    static_pol = AdmittanceDockingPolicy(
        AdmittanceDockingConfig(
            peg_exposed_length=sc.workpiece.exposed_length,
            hole_depth=sc.workpiece.hole_depth,
            tare_mode="world_static",
        )
    )
    static_pol.reset(obs)
    static_err = 0.0
    for _ in range(int(round(6.0 / env_static.dt))):
        obs, _ = env_static.step(static_pol.act(obs))
        if static_pol._tare_done:
            # Measure free-space bias drift once tilted by 40 deg.
            q_rot = quat_normalize(
                quat_mul(rotvec_to_quat(np.array([math.radians(40.0), 0.0, 0.0])), obs.tcp_quat)
            )
            for _ in range(35):
                obs, _ = env_static.step(
                    _pose_cmd(obs.tcp_pos, q_rot, sc.nominal_socket_quat or (1.0, 0.0, 0.0, 0.0))
                )
            static_err = float(np.linalg.norm(obs.wrench_ft[:3] - static_pol._wrench_bias[:3]))
            break
    assert static_err > 0.15, f"Expected static tare bias drift > 0.15 N, got {static_err:.4f} N"


@pytest.mark.parametrize("sc_name", ["horizontal_rod", "tilted_30deg_rod"])
@pytest.mark.parametrize("ctrl_name", ["impedance_se3", "diff_ik"])
def test_horizontal_and_tilted_rod_acceptance(sc_name: str, ctrl_name: str) -> None:
    """Acceptance: >= 90% success, 500 Hz peak < 15 N, zero illegal collisions (default policy cfg)."""
    sc = resolve_scenarios(sc_name)[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, ctrl_name, seed=42)

    successes = 0
    peaks: list[float] = []
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["admittance"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=sc.max_duration_s)
        peaks.append(float(info["episode_peak_contact_force"]))
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1

    assert successes == 6, f"{sc_name}/{ctrl_name}: expected >= 90% (6/6), got {successes}/6"
    assert max(peaks) < 15.0, f"{sc_name}/{ctrl_name}: 500 Hz peak force {max(peaks):.2f} N >= 15 N (peaks={peaks})"


def test_rod_tilt_3deg_and_seated_attitude_hold() -> None:
    """Acceptance: >= 80% success on ±3 deg tilt; SEATED holds converged tilt without snapping back."""
    sc = resolve_scenarios("rod_tilt_3deg")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, "impedance_se3", seed=42)

    successes = 0
    checked_hold = False
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["admittance"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        assert isinstance(policy, AdmittanceDockingPolicy)
        obs = env.reset(offset=off, seed=42 + idx)
        policy.reset(obs)
        q_target = policy._q_target.copy()
        last_insert_q = None
        seated_qs: list[np.ndarray] = []
        seated_peaks: list[float] = []
        max_steps = int(round(sc.max_duration_s / env.dt))
        info: dict[str, object] = {}
        for _ in range(max_steps):
            prev_state = policy.state
            cmd = policy.act(obs)
            if prev_state == "INSERT" and policy.state == "INSERT":
                last_insert_q = cmd.quat.copy()
            obs, info = env.step(cmd)
            if policy.is_seated:
                seated_qs.append(cmd.quat.copy())
                seated_peaks.append(float(info["step_peak_contact_force"]))
                if len(seated_qs) >= 10:
                    break
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1
        if last_insert_q is not None and seated_qs:
            # Verify SEATED strictly holds converged tilt (never snaps back to _q_target).
            for q_s in seated_qs:
                hold_diff = float(np.linalg.norm(quat_error_rotvec(q_s, last_insert_q)))
                assert hold_diff < math.radians(0.5), (
                    f"SEATED drifted from converged INSERT quat by {math.degrees(hold_diff):.2f} deg"
                )
            tilt_from_nom = math.hypot(float(off[3]), float(off[4]))
            if tilt_from_nom > math.radians(1.5):
                # Settled hold must stay calm (no sustained wall-slam after holding converged tilt).
                assert float(np.median(seated_peaks)) < 15.0, f"SEATED median force too high: {seated_peaks}"
                assert seated_peaks[-1] < 10.0, f"SEATED did not settle cleanly: {seated_peaks}"
                checked_hold = True

    assert successes >= 5, f"rod_tilt_3deg successes={successes}/6 (need >= 5/6)"
    assert checked_hold, "Did not verify tilted SEATED stability on a > 1.5 deg perturbed episode"

    # Explicit non-zero converged tilt test: SEATED must hold converged _theta_u/_theta_v (never snap to _q_target).
    hold_pol = AdmittanceDockingPolicy(
        AdmittanceDockingConfig(
            peg_exposed_length=sc.workpiece.exposed_length,
            hole_depth=sc.workpiece.hole_depth,
            auto_tare=False,
        )
    )
    obs0 = env.reset(offset=offs[0], seed=42)
    hold_pol.reset(obs0)
    q_nom = hold_pol._q_target.copy()
    hold_pol._contact_w = 0.0
    hold_pol._state = "INSERT"
    hold_pol._theta_u = math.radians(2.8)
    hold_pol._theta_v = math.radians(-1.2)
    hold_pol._q_cmd = hold_pol._command_quat(dither_rad=0.0)
    q_conv = hold_pol._q_cmd.copy()
    obs_bot = Observation(
        q=obs0.q,
        dq=obs0.dq,
        tau_measured=obs0.tau_measured,
        tcp_pos=hold_pol._tf.tip_pivot_tcp_pos(
            np.array([0.0, 0.0, -sc.workpiece.hole_depth]), q_conv, sc.workpiece.exposed_length
        ),
        tcp_quat=q_conv,
        tcp_vel=np.zeros(6),
        wrench_ft=np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
        wrench_jac=np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
        nominal_hole_pos=obs0.nominal_hole_pos,
        nominal_hole_quat=obs0.nominal_hole_quat,
        time=1.0,
    )
    for k in range(8):
        obs_bot.time = 1.0 + 0.02 * (k + 1)
        cmd = hold_pol.act(obs_bot)
        assert float(np.linalg.norm(quat_error_rotvec(cmd.quat, q_conv))) < math.radians(0.1)
    assert hold_pol.is_seated
    assert float(np.linalg.norm(quat_error_rotvec(cmd.quat, q_nom))) > math.radians(2.5)


def test_rect_yaw_15deg_admittance_acceptance() -> None:
    """Acceptance: AdmittanceDockingPolicy >= 80% success with yaw_error_rad <= 5 deg."""
    sc = resolve_scenarios("rect_yaw_15deg")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, "impedance_se3", seed=42)

    successes = 0
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["admittance"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=sc.max_duration_s)
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            assert float(info["yaw_error_rad"]) <= math.radians(5.0)
            successes += 1

    assert successes >= 5, f"rect_yaw_15deg successes={successes}/6 (need >= 5/6)"


def test_rod_no_chamfer_tilt_align_acceptance() -> None:
    """Acceptance: TiltAndAlignPolicy >= 90% success on chamferless rod_no_chamfer."""
    sc = resolve_scenarios("rod_no_chamfer")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, "impedance_se3", seed=42)

    successes = 0
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["tilt_align"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=sc.max_duration_s)
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1

    assert successes == 6, f"rod_no_chamfer TiltAlign: expected >= 90% (6/6), got {successes}/6"


def test_tilt_align_lowest_edge_invariant_under_tilt() -> None:
    """Lowest-edge height remains 0 on a flat plate regardless of wrist tilt angle."""
    wp = rod_insert(clearance=0.000507)
    r_peg = 0.0045 - 0.000507
    policy = TiltAndAlignPolicy(
        TiltAndAlignConfig(
            peg_exposed_length=wp.exposed_length,
            hole_depth=wp.hole_depth,
            peg_radius=r_peg,
        )
    )
    q0 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    dummy_obs = Observation(
        q=np.zeros(7),
        dq=np.zeros(7),
        tau_measured=np.zeros(7),
        tcp_pos=np.array([0.5, 0.0, 0.1]),
        tcp_quat=q0,
        tcp_vel=np.zeros(6),
        wrench_ft=np.zeros(6),
        wrench_jac=np.zeros(6),
        nominal_hole_pos=np.array([0.5, 0.0, 0.0]),
        nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        time=0.0,
    )
    policy.reset(dummy_obs)
    for deg in (0.0, 2.3, 6.0, 8.5):
        rad = math.radians(deg)
        q_tcp = quat_normalize(quat_mul(rotvec_to_quat(np.array([0.0, rad, 0.0])), q0))
        obs_tilt = Observation(
            q=np.zeros(7),
            dq=np.zeros(7),
            tau_measured=np.zeros(7),
            tcp_pos=np.array([0.5, 0.0, 0.1]),
            tcp_quat=q_tcp,
            tcp_vel=np.zeros(6),
            wrench_ft=np.zeros(6),
            wrench_jac=np.zeros(6),
            nominal_hole_pos=np.array([0.5, 0.0, 0.0]),
            nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            time=0.02,
        )
        # On a flat plate z=0, bottom center sits at +r_peg * sin(theta).
        edge_w = policy._lowest_edge_w(obs_tilt, tip_w=r_peg * math.sin(rad))
        assert abs(edge_w) < 1e-10, f"deg={deg}: expected edge_w=0, got {edge_w}"


def test_wedging_retract_recover_guard_and_attempt_cap() -> None:
    """Synthetic stalled INSERT with high bending moment enters RETRACT_RECOVER and caps at max_retract_attempts."""
    policy = AdmittanceDockingPolicy(
        AdmittanceDockingConfig(
            peg_exposed_length=0.035,
            hole_depth=0.025,
            peg_radius=0.004,
            auto_tare=False,
            wrench_lpf_alpha=1.0,
            moment_lpf_alpha=1.0,
            jam_stall_time=0.10,
            jam_force_threshold=3.0,
            wedge_moment_ratio=1.2,
            retract_distance=0.0020,
            retract_vel=0.010,
            retract_dwell_time=0.04,
            retract_timeout=0.30,
            max_retract_attempts=3,
        )
    )
    q_tcp = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    hole_pos = np.array([0.5, 0.0, 0.0], dtype=np.float64)
    obs0 = Observation(
        q=np.zeros(7),
        dq=np.zeros(7),
        tau_measured=np.zeros(7),
        tcp_pos=np.array([0.5, 0.0, 0.029]),  # tip at z = -0.006 (inside bore)
        tcp_quat=q_tcp,
        tcp_vel=np.zeros(6),
        wrench_ft=np.zeros(6),
        wrench_jac=np.zeros(6),
        nominal_hole_pos=hole_pos,
        nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        time=0.0,
    )
    policy.reset(obs0)
    policy._contact_w = 0.0
    policy._state = "INSERT"
    policy._tip_ref_T = np.array([0.0, 0.0, -0.006], dtype=np.float64)
    policy._reset_wedge_state(0.006)

    # Moment at tip: tu = 0.05 N*m -> wedge ratio = 0.05 / (0.004 * 5.0) = 2.5 > 1.2!
    # At TCP, force=[0,0,5.0] produces no moment from r=[0,0,-0.035], so tau_tcp = [0.05, 0, 0].
    wedged_w = np.array([0.0, 0.0, 5.0, 0.05, 0.0, 0.0], dtype=np.float64)
    transitions = 0
    prev_state = policy.state
    t = 0.0
    retracted_above = False
    for _ in range(180):
        t += 0.02
        tip_z = -0.006  # stays wedged so RETRACT_RECOVER ramps _tip_ref_T[2] upward along +z_T
        obs = Observation(
            q=np.zeros(7),
            dq=np.zeros(7),
            tau_measured=np.zeros(7),
            tcp_pos=np.array([0.5, 0.0, tip_z + 0.035]),
            tcp_quat=q_tcp,
            tcp_vel=np.zeros(6),
            wrench_ft=wedged_w.copy(),
            wrench_jac=wedged_w.copy(),
            nominal_hole_pos=hole_pos,
            nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            time=t,
        )
        cmd = policy.act(obs)
        if prev_state == "INSERT" and policy.state == "RETRACT_RECOVER":
            transitions += 1
            assert policy._tip_ref_T[2] >= -0.006 - 1e-12
        if policy.state == "RETRACT_RECOVER" and cmd.pos[2] - 0.035 > -0.0058:
            retracted_above = True
        prev_state = policy.state

    assert transitions == 3, f"Expected exactly 3 RETRACT_RECOVER attempts, got {transitions}"
    assert retracted_above, "RETRACT_RECOVER never commanded retraction along +z_T"
    assert policy.state == "INSERT"


def test_horizontal_rect_6dof_and_spiral_smoke() -> None:
    """End-to-end check on horizontal_rect_6dof (ImpedanceSE3) and coordinate-free Spiral on horizontal_rod."""
    sc_rect = resolve_scenarios("horizontal_rect_6dof")[0]
    report = BenchmarkRunner(
        policies=[DEFAULT_POLICIES["admittance"]],
        controllers=[DEFAULT_CONTROLLERS["impedance_se3"]],
        scenarios=[sc_rect],
        num_episodes=3,
        seed=42,
        verbose=False,
    ).run()
    assert len(report.episodes) == 3
    for rec in report.episodes:
        assert math.isfinite(rec.peak_force_50hz_n)
        assert math.isfinite(rec.peak_force_500hz_n)
        assert math.isfinite(rec.docking_time_s)
        assert rec.illegal_collisions == 0
    assert sum(int(r.success) for r in report.episodes) >= 2

    # Confirm SpiralSearchPolicy is coordinate-free on horizontal_rod as well.
    sc_h = resolve_scenarios("horizontal_rod")[0]
    env_h = _make_env_for_scenario(sc_h, "impedance_se3", seed=42)
    spiral = DEFAULT_POLICIES["spiral"].factory(sc_h.workpiece, "ft")
    assert isinstance(spiral, SpiralSearchPolicy)
    _configure_policy_for_scenario(spiral, sc_h)
    off = generate_offsets(sc_h, 6, seed=42)[0]
    _, info = _run_episode(env_h, spiral, off, seed=42, max_duration_s=55.0)
    assert int(info["illegal_collision_count"]) == 0
    assert bool(info["is_inserted"])


def test_compliance_starvation_self_healing() -> None:
    """Zero-deflection rim torque must not crush _cz_est; pegged-at-leash low force recovers upward."""
    policy = TiltAndAlignPolicy(
        TiltAndAlignConfig(peg_exposed_length=0.035, hole_depth=0.025, auto_tare=False)
    )
    policy._tip_ref_T = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    policy._cz_est = 0.0009

    # Rotational edge contact (fn > 1.0 N, w_deflect <= 5e-5 m) must NOT crush _cz_est.
    for _ in range(10):
        policy._update_compliance_estimate(tip_w=2e-5, fn=2.5, active_w_leash=0.0011)
    assert math.isclose(policy._cz_est, 0.0009, rel_tol=1e-12)

    # allow_downward_update=False also blocks downward corruption even at larger deflection.
    for _ in range(10):
        policy._update_compliance_estimate(
            tip_w=0.0002, fn=2.5, active_w_leash=0.0011, allow_downward_update=False
        )
    assert math.isclose(policy._cz_est, 0.0009, rel_tol=1e-12)

    # Starvation latch self-healing: artificially crushed _cz_est pegged at leash with fn=0.25 N recovers upward.
    policy._cz_est = 0.00008
    leash = policy._adaptive_z_leash(0.0020, policy.cfg.insert_entry_leash_force_cap)
    for _ in range(25):
        policy._update_compliance_estimate(tip_w=leash, fn=0.25, active_w_leash=leash)
    assert policy._cz_est > 0.0007, f"Expected upward recovery from starvation latch, got {policy._cz_est:.6f}"


@pytest.mark.parametrize("ctrl_name", ["impedance_se3", "diff_ik"])
def test_tilt_align_horizontal_rod_both_controllers(ctrl_name: str) -> None:
    """TiltAndAlignPolicy must recover cleanly from compliance starvation on horizontal_rod."""
    sc = resolve_scenarios("horizontal_rod")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, ctrl_name, seed=42)

    successes = 0
    peaks: list[float] = []
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["tilt_align"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=sc.max_duration_s)
        peaks.append(float(info["episode_peak_contact_force"]))
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1

    assert successes == 6, f"horizontal_rod TiltAlign/{ctrl_name}: expected 6/6, got {successes}/6"
    if ctrl_name == "diff_ik":
        assert max(peaks) < 20.0, f"DiffIK TiltAlign spike too high: {max(peaks):.2f} N (peaks={peaks})"


def test_tilt_align_no_chamfer_diff_ik_robustness() -> None:
    """Compliance-scaled & force-gated un-tilting slashes DiffIK spikes on rod_no_chamfer."""
    sc = resolve_scenarios("rod_no_chamfer")[0]
    offs = generate_offsets(sc, 6, seed=42)
    env = _make_env_for_scenario(sc, "diff_ik", seed=42)

    successes = 0
    peaks: list[float] = []
    for idx, off in enumerate(offs):
        policy = DEFAULT_POLICIES["tilt_align"].factory(sc.workpiece, sc.wrench_source)
        _configure_policy_for_scenario(policy, sc)
        _, info = _run_episode(env, policy, off, seed=42 + idx, max_duration_s=sc.max_duration_s)
        peaks.append(float(info["episode_peak_contact_force"]))
        assert int(info["illegal_collision_count"]) == 0
        if bool(info["is_inserted"]):
            successes += 1

    assert successes >= 4, f"rod_no_chamfer TiltAlign/diff_ik: expected >= 4/6, got {successes}/6"
    assert max(peaks) < 25.0, f"rod_no_chamfer TiltAlign/diff_ik peak too high: {max(peaks):.2f} N (peaks={peaks})"
