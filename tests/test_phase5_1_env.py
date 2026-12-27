"""Phase 5.1 verification tests: 6-DoF spatial scenes, realistic sensing, and eval upgrade."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from controllers import ActionCommand, DiffIKController, TaskSpaceImpedanceController
from controllers.math_utils import (
    get_arm_indices,
    get_site_jacobian,
    quat_normalize,
    quat_rotate_z,
    quat_to_rotvec,
    rotvec_to_quat,
)
from envs import AssemblyEnv
from envs.base_arm_env import Observation
from eval import (
    DEFAULT_CONTROLLERS,
    BenchmarkRunner,
    PolicySpec,
    ScenarioConfig,
    generate_offsets,
    make_6dof_ladder,
    plot_6d_ft_trace,
    plot_difficulty_ladder,
    resolve_scenarios,
)
from policies import BasePolicy
from sim import (
    ARM_JOINT_NAMES,
    FIXTURE_BACKING_GEOM,
    FIXTURE_BITS,
    FIXTURE_PILLAR_GEOM,
    HORIZONTAL_HOME_QPOS,
    HORIZONTAL_MOUTH_POS,
    HORIZONTAL_SOCKET_POS,
    HORIZONTAL_SOCKET_QUAT,
    MOUTH_SITE,
    TCP_SITE,
    TILTED_30_HOME_QPOS,
    TILTED_30_MOUTH_POS,
    TILTED_30_SOCKET_POS,
    TILTED_30_SOCKET_QUAT,
    TIP_SITE,
    AssemblySceneConfig,
    SensorNoiseConfig,
    build_assembly_model,
    peg_insert_rect,
    rod_insert,
    socket_origin_from_mouth,
)


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    q = quat_normalize(quat)
    flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(flat, q)
    return flat.reshape(3, 3)


def _solve_tip_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tip_target: np.ndarray,
    R_mouth: np.ndarray,
    q_init: np.ndarray,
    exposed_length: float,
    max_iter: int = 200,
) -> tuple[np.ndarray, float, float, float, float]:
    """Damped-least-squares IK placing ``tip`` at ``tip_target`` aligned with ``R_mouth``."""
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE)
    _, dof_ids, q_min, q_max = get_arm_indices(model, ARM_JOINT_NAMES)

    R_tcp_des = R_mouth @ np.diag([-1.0, 1.0, -1.0])
    tcp_target = tip_target - R_tcp_des @ np.array([0.0, 0.0, exposed_length], dtype=np.float64)
    q = q_init.copy()

    for _ in range(max_iter):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        p_err = tcp_target - data.site_xpos[tcp_id]
        R_cur = data.site_xmat[tcp_id].reshape(3, 3)
        q_err = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_err, (R_tcp_des @ R_cur.T).ravel())
        r_err = quat_to_rotvec(q_err)
        err = np.concatenate([p_err, r_err])
        if np.linalg.norm(p_err) < 1e-6 and np.linalg.norm(r_err) < 1e-6:
            break
        J = get_site_jacobian(model, data, tcp_id, dof_ids)
        jjt = J @ J.T + 1e-6 * np.eye(6, dtype=np.float64)
        dq = J.T @ np.linalg.solve(jjt, err)
        q = np.clip(q + 0.5 * dq, q_min + 0.02, q_max - 0.02)

    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    pos_err = float(np.linalg.norm(data.site_xpos[tip_id] - tip_target))
    R_cur = data.site_xmat[tcp_id].reshape(3, 3)
    rot_err = float(
        math.acos(np.clip(0.5 * (np.trace(R_tcp_des.T @ R_cur) - 1.0), -1.0, 1.0))
    )
    J = get_site_jacobian(model, data, tcp_id, dof_ids)
    sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
    min_margin_deg = float(math.degrees(np.min(np.minimum(q - q_min, q_max - q))))
    return q, pos_err, rot_err, sigma_min, min_margin_deg


def _run_task_frame_descent(
    env: AssemblyEnv,
    target_depth: float,
    hover_clearance: float = 0.008,
    settle_steps: int = 50,
    descent_steps: int = 90,
    dwell_steps: int = 25,
):
    """Move along nominal task-frame normal ``+z_T -> -z_T`` to insert and dwell."""
    obs = env.reset(offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert obs.nominal_hole_pos is not None and obs.nominal_hole_quat is not None
    R_T = _quat_to_mat(obs.nominal_hole_quat)
    z_T = R_T[:, 2]
    q_init = obs.tcp_quat.copy()
    L_exp = env.workpiece.exposed_length

    p_hover = obs.nominal_hole_pos + (L_exp + hover_clearance) * z_T
    p_target = obs.nominal_hole_pos + (L_exp - target_depth) * z_T
    p_start = obs.tcp_pos.copy()

    n_approach = max(1, settle_steps // 2)
    for i in range(1, settle_steps + 1):
        alpha = min(1.0, i / n_approach)
        pos = (1.0 - alpha) * p_start + alpha * p_hover
        obs, info = env.step(ActionCommand(mode="pose", pos=pos, quat=q_init))

    v_desc_lin = (p_target - p_hover) / (descent_steps * env.dt)
    v_desc = np.concatenate([v_desc_lin, np.zeros(3, dtype=np.float64)])
    for i in range(1, descent_steps + 1):
        alpha = i / descent_steps
        pos = (1.0 - alpha) * p_hover + alpha * p_target
        obs, info = env.step(ActionCommand(mode="pose", pos=pos, quat=q_init, vel=v_desc))

    ft_task_dwell = []
    jac_task_dwell = []
    for _ in range(dwell_steps):
        obs, info = env.step(ActionCommand(mode="pose", pos=p_target, quat=q_init))
        ft_task_dwell.append(
            np.concatenate([R_T.T @ obs.wrench_ft[:3], R_T.T @ obs.wrench_ft[3:]])
        )
        jac_task_dwell.append(
            np.concatenate([R_T.T @ obs.wrench_jac[:3], R_T.T @ obs.wrench_jac[3:]])
        )
        assert np.all(np.isfinite(obs.q))
        assert np.all(np.isfinite(obs.wrench_ft))
        assert np.all(np.isfinite(obs.wrench_jac))

    return obs, info, np.mean(ft_task_dwell, axis=0), np.mean(jac_task_dwell, axis=0)


def test_socket_origin_and_verified_home_poses() -> None:
    """Verify socket_origin_from_mouth math and IK-verified 4 cm hover home configurations."""
    assert np.allclose(
        socket_origin_from_mouth(HORIZONTAL_MOUTH_POS, HORIZONTAL_SOCKET_QUAT, 0.060),
        [0.61, 0.0, 0.55],
        atol=1e-12,
    )
    assert np.allclose(HORIZONTAL_SOCKET_POS, [0.61, 0.0, 0.55], atol=1e-12)

    for label, s_pos, s_quat, m_pos, q0 in (
        (
            "horizontal",
            HORIZONTAL_SOCKET_POS,
            HORIZONTAL_SOCKET_QUAT,
            HORIZONTAL_MOUTH_POS,
            HORIZONTAL_HOME_QPOS,
        ),
        (
            "tilted_30",
            TILTED_30_SOCKET_POS,
            TILTED_30_SOCKET_QUAT,
            TILTED_30_MOUTH_POS,
            TILTED_30_HOME_QPOS,
        ),
    ):
        cfg = AssemblySceneConfig(
            nominal_socket_pos=s_pos,
            nominal_socket_quat=s_quat,
            initial_qpos=tuple(float(v) for v in q0),
            disable_arm_collisions=False,
        )
        model, data = build_assembly_model(cfg)
        assert data.ncon == 0, f"{label} has initial collision (ncon={data.ncon})"

        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE)
        mouth_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MOUTH_SITE)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        _, dof_ids, q_min, q_max = get_arm_indices(model, ARM_JOINT_NAMES)

        mouth_actual = data.site_xpos[mouth_id]
        R_mouth = data.site_xmat[mouth_id].reshape(3, 3)
        R_tip = data.site_xmat[tip_id].reshape(3, 3)
        tip_rel = R_mouth.T @ (data.site_xpos[tip_id] - mouth_actual)

        assert np.allclose(mouth_actual, m_pos, atol=1e-9)
        assert 0.03 <= tip_rel[2] <= 0.05, f"{label} hover gap={tip_rel[2]*100:.2f} cm"
        assert float(np.linalg.norm(tip_rel[:2])) < 0.001
        assert float(np.dot(R_tip[:, 2], R_mouth[:, 2])) > math.cos(math.radians(0.2))

        J = get_site_jacobian(model, data, tcp_id, dof_ids)
        smin = float(np.linalg.svd(J, compute_uv=False)[-1])
        min_marg_deg = float(math.degrees(np.min(np.minimum(q0 - q_min, q_max - q0))))
        assert smin >= 0.15, f"{label} sigma_min={smin:.4f} < 0.15"
        assert min_marg_deg >= 15.0, f"{label} min joint margin={min_marg_deg:.2f} deg"

        # Static worldbody fixture stand must exist with FIXTURE_BITS=(1, 3), no legacy pedestal.
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wp_socket_pedestal") < 0
        backing_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FIXTURE_BACKING_GEOM)
        pillar_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FIXTURE_PILLAR_GEOM)
        assert backing_id >= 0 and pillar_id >= 0
        assert int(model.geom_bodyid[backing_id]) == 0
        assert int(model.geom_bodyid[pillar_id]) == 0
        assert (int(model.geom_contype[backing_id]), int(model.geom_conaffinity[backing_id])) == FIXTURE_BITS
        assert (int(model.geom_contype[pillar_id]), int(model.geom_conaffinity[pillar_id])) == FIXTURE_BITS


@pytest.mark.parametrize("scenario", make_6dof_ladder(), ids=lambda sc: sc.name)
def test_6dof_ladder_ik_reachability_manipulability_and_clearance(scenario: ScenarioConfig) -> None:
    """Every 6-DoF ladder scenario is collision-free, IK-reachable, and well-conditioned at extremes."""
    scene_kwargs: dict[str, object] = {
        "workpiece": scenario.workpiece,
        "disable_arm_collisions": False,  # Always check full arm + floor + stand collisions.
        "initial_qpos": scenario.initial_qpos,
    }
    if scenario.nominal_socket_pos is not None:
        scene_kwargs["nominal_socket_pos"] = scenario.nominal_socket_pos
    if scenario.nominal_socket_quat is not None:
        scene_kwargs["nominal_socket_quat"] = scenario.nominal_socket_quat
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(**scene_kwargs),  # type: ignore[arg-type]
        offset_xy_range=scenario.offset_xy_range,
        offset_yaw_range=scenario.offset_yaw_range,
        offset_z_range=scenario.offset_z_range,
        offset_tilt_range=scenario.offset_tilt_range,
    )
    obs = env.reset(offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    info = env.get_info()
    assert info["ncon"] == 0, f"{scenario.name} initial nominal ncon={info['ncon']}"
    assert info["min_manipulability"] > 0.08

    # Collect stand & socket plate geom IDs when stand is present to assert >= 12 mm clearance.
    backing_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, FIXTURE_BACKING_GEOM)
    pillar_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, FIXTURE_PILLAR_GEOM)
    stand_ids = [gid for gid in (backing_id, pillar_id) if gid >= 0]
    plate_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "socket_plate")
    socket_geom_ids = [
        gid
        for gid in range(env.model.ngeom)
        if int(env.model.geom_bodyid[gid]) == plate_body_id
    ]

    # Sample extreme 6-DoF corners (keeping corner count concise for fast CI).
    xy_vals = (-scenario.offset_xy_range, scenario.offset_xy_range) if scenario.offset_xy_range > 0 else (0.0,)
    z_vals = (-scenario.offset_z_range, scenario.offset_z_range) if scenario.offset_z_range > 0 else (0.0,)
    tilt_vals = (-scenario.offset_tilt_range, scenario.offset_tilt_range) if scenario.offset_tilt_range > 0 else (0.0,)
    yaw_vals = (-scenario.offset_yaw_range, scenario.offset_yaw_range) if scenario.offset_yaw_range > 0 else (0.0,)

    q_seed = obs.q.copy()
    fromto = np.empty(6, dtype=np.float64)
    checked = 0
    for du in xy_vals:
        for dv in xy_vals:
            for dw in z_vals:
                for da in tilt_vals:
                    for db in tilt_vals:
                        for dg in yaw_vals:
                            if checked >= 16 and not (du == xy_vals[-1] and dv == xy_vals[-1]):
                                continue
                            env.reset(offset=(du, dv, dw, da, db, dg))
                            mouth_pos = env.data.site_xpos[env._mouth_site_id].copy()
                            R_mouth = env.data.site_xmat[env._mouth_site_id].reshape(3, 3).copy()
                            tip_bot = mouth_pos - scenario.workpiece.hole_depth * R_mouth[:, 2]

                            _, pos_err, rot_err, smin, min_marg_deg = _solve_tip_ik(
                                env.model,
                                env.data,
                                tip_bot,
                                R_mouth,
                                q_seed,
                                scenario.workpiece.exposed_length,
                            )
                            assert pos_err < 1e-4, f"{scenario.name} corner IK pos_err={pos_err}"
                            assert rot_err < math.radians(0.1), f"{scenario.name} corner IK rot_err={rot_err}"
                            assert smin > 0.08, f"{scenario.name} corner sigma_min={smin:.4f}"
                            assert min_marg_deg > 10.0, f"{scenario.name} corner margin={min_marg_deg:.2f} deg"
                            assert env._count_illegal_collisions() == 0, (
                                f"{scenario.name} corner has illegal collision"
                            )

                            for sid in stand_ids:
                                for pgid in socket_geom_ids:
                                    dist = float(
                                        mujoco.mj_geomDistance(
                                            env.model, env.data, sid, pgid, 0.2, fromto
                                        )
                                    )
                                    assert dist >= 0.012, (
                                        f"{scenario.name} stand clearance {dist*1000:.2f} mm < 12 mm"
                                    )
                            checked += 1


@pytest.mark.parametrize(
    "label,s_pos,s_quat,q0",
    [
        ("horizontal_rod", HORIZONTAL_SOCKET_POS, HORIZONTAL_SOCKET_QUAT, HORIZONTAL_HOME_QPOS),
        ("tilted_30deg_rod", TILTED_30_SOCKET_POS, TILTED_30_SOCKET_QUAT, TILTED_30_HOME_QPOS),
    ],
)
@pytest.mark.parametrize("ctrl_factory", [TaskSpaceImpedanceController, DiffIKController])
def test_scripted_zero_offset_insertion_horizontal_and_tilted(
    label: str,
    s_pos: tuple[float, float, float],
    s_quat: tuple[float, float, float, float],
    q0: np.ndarray,
    ctrl_factory,
) -> None:
    """Both Impedance and DiffIK insert cleanly along -z_T with fn > 2 N and zero illegal collisions."""
    ctrl = ctrl_factory()
    wp = rod_insert()
    env = AssemblyEnv(
        controller=ctrl,
        scene_cfg=AssemblySceneConfig(
            actuation_mode=ctrl.actuation_mode,
            workpiece=wp,
            nominal_socket_pos=s_pos,
            nominal_socket_quat=s_quat,
            initial_qpos=tuple(float(v) for v in q0),
            disable_arm_collisions=False,
        ),
    )
    _, info, ft_T, jac_T = _run_task_frame_descent(
        env, target_depth=wp.hole_depth + 0.005
    )
    assert info["is_inserted"], (
        f"{label}/{type(ctrl).__name__} failed: depth={info['insertion_depth']*1000:.2f} mm, "
        f"lat={info['lateral_error']*1000:.3f} mm, tilt={math.degrees(info['tilt_error_rad']):.2f} deg"
    )
    assert info["tilt_error_rad"] <= math.radians(3.0)
    assert info["illegal_collision_count"] == 0
    assert info["min_manipulability"] > 0.08
    # Task-frame normal reaction force fn > 2.0 N, matching wrench_jac.
    assert ft_T[2] > 2.0, f"{label} expected task-frame fn > 2 N, got {ft_T[2]:.3f}"
    assert jac_T[2] > 2.0
    assert np.allclose(ft_T[:3], jac_T[:3], atol=0.12)
    assert np.allclose(ft_T[3:], jac_T[3:], atol=0.008)


def test_mouth_centered_6dof_perturbation_and_no_vision_contract() -> None:
    """Rotating socket by (±3°, ±3°, ±15°) leaves mouth center invariant (< 1e-6 m) and leaks nothing."""
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(
            workpiece=peg_insert_rect(),
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
            disable_arm_collisions=False,
        ),
    )
    obs0 = env.reset(offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert obs0.nominal_hole_pos is not None and obs0.nominal_hole_quat is not None
    mouth0 = env.data.site_xpos[env._mouth_site_id].copy()
    assert np.allclose(mouth0, HORIZONTAL_MOUTH_POS, atol=1e-9)

    for s_r in (-1.0, 1.0):
        for s_p in (-1.0, 1.0):
            for s_y in (-1.0, 1.0):
                off6 = (
                    0.0,
                    0.0,
                    0.0,
                    s_r * math.radians(3.0),
                    s_p * math.radians(3.0),
                    s_y * math.radians(15.0),
                )
                obs = env.reset(offset=off6)
                info = env.get_info()
                mouth_cur = env.data.site_xpos[env._mouth_site_id]
                assert float(np.linalg.norm(mouth_cur - mouth0)) < 1e-6
                assert np.allclose(obs.nominal_hole_pos, obs0.nominal_hole_pos, atol=1e-12)
                assert np.allclose(obs.nominal_hole_quat, obs0.nominal_hole_quat, atol=1e-12)
                assert info["socket_offset"].shape == (3,)
                assert info["socket_offset_6d"].shape == (6,)
                assert np.allclose(info["socket_offset_6d"], off6, atol=1e-12)
                assert np.allclose(info["socket_offset"], [0.0, 0.0, off6[5]], atol=1e-12)

    # Check non-zero task-frame translation (du, dv, dw) shifts mouth along R_T.
    R_T = _quat_to_mat(obs0.nominal_hole_quat)
    env.reset(offset=(0.004, -0.003, 0.002, math.radians(2.0), -math.radians(1.5), math.radians(10.0)))
    mouth_shifted = env.data.site_xpos[env._mouth_site_id]
    expected = mouth0 + R_T @ np.array([0.004, -0.003, 0.002], dtype=np.float64)
    assert float(np.linalg.norm(mouth_shifted - expected)) < 1e-6


def test_sensor_bias_frame_and_payload_error_match_eq_2_6() -> None:
    """Verify wrench_ft matches eq (2.6) to < 1e-5 at two wrist orientations; wrench_jac unaffected."""
    noise_cfg = SensorNoiseConfig(
        lpf_alpha=1.0,
        force_noise_std=0.0,
        torque_noise_std=0.0,
        force_bias_range=0.35,
        torque_bias_range=0.008,
        bias_frame="sensor",
        payload_mass_error_range=0.050,
        payload_com_error_range=0.020,
    )
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        noise_cfg=noise_cfg,
        seed=123,
    )
    env_ideal = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        noise_cfg=SensorNoiseConfig(),
        seed=123,
    )

    obs = env.reset(offset=(0.0, 0.0, 0.0), qpos=HORIZONTAL_HOME_QPOS, seed=123)
    env_ideal.reset(offset=(0.0, 0.0, 0.0), qpos=HORIZONTAL_HOME_QPOS, seed=123)

    b_f = env.sensors.ft_bias_local[:3]
    b_t = env.sensors.ft_bias_local[3:]
    dm = env.sensors.payload_mass_error
    dc = env.sensors.payload_com_error_local
    m_true = env.sensors.tool_mass_true
    m_est = m_true - dm
    g = env.model.opt.gravity.copy()

    assert np.linalg.norm(b_f) > 0.01
    assert np.linalg.norm(b_t) > 1e-4
    assert abs(dm) > 1e-4
    assert np.linalg.norm(dc) > 1e-4

    ft_site_id = env.sensors._ft_site_id
    assert ft_site_id is not None
    tcp_site_id = env.sensors._tcp_site_id

    for pose_q in (HORIZONTAL_HOME_QPOS, TILTED_30_HOME_QPOS):
        env.data.qpos[:7] = pose_q
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env_ideal.data.qpos[:7] = pose_q
        env_ideal.data.qvel[:] = 0.0
        mujoco.mj_forward(env_ideal.model, env_ideal.data)

        r_noisy = env.sensors.read(env.model, env.data, rng=None)
        r_ideal = env_ideal.sensors.read(env_ideal.model, env_ideal.data, rng=None)

        R_F = env.data.site_xmat[ft_site_id].reshape(3, 3)
        p_F = env.data.site_xpos[ft_site_id]
        p_tcp = env.data.site_xpos[tcp_site_id]
        p_F_to_tcp_local = R_F.T @ (p_tcp - p_F)

        first_moment_world = np.zeros(3, dtype=np.float64)
        for bid in env.sensors._tool_body_ids:
            mb = float(env.model.body_mass[bid])
            if mb > 0.0:
                first_moment_world += mb * (env.data.xipos[bid] - p_F)
        c_true_local = R_F.T @ (first_moment_world / m_true)

        # Equation (2.6):
        f_err_expected = -(R_F @ b_f) + dm * g
        b_t_tilde = b_t - np.cross(p_F_to_tcp_local, b_f)
        mu_local = dm * (c_true_local - p_F_to_tcp_local) + m_est * dc
        t_err_expected = -(R_F @ b_t_tilde) + np.cross(R_F @ mu_local, g)

        ft_err = r_noisy.wrench_ft - r_ideal.wrench_ft
        assert np.allclose(ft_err[:3], f_err_expected, atol=1e-6), (
            f"force err mismatch: got {ft_err[:3]}, expected {f_err_expected}"
        )
        assert np.allclose(ft_err[3:], t_err_expected, atol=1e-6), (
            f"torque err mismatch: got {ft_err[3:]}, expected {t_err_expected}"
        )
        # wrench_jac is untouched by payload calibration errors (only its independent world bias applies).
        jac_err = r_noisy.wrench_jac - r_ideal.wrench_jac
        assert np.allclose(jac_err, env.sensors._jac_bias, atol=1e-12)

    # Pure CoM error with dm == 0 must STILL produce exact non-zero torque residual!
    env.sensors._ft_bias_local[:] = 0.0
    env.sensors._payload_mass_error = 0.0
    env.sensors._payload_com_error_local[:] = np.array([0.0, 0.0, 0.02])
    env.data.qpos[:7] = HORIZONTAL_HOME_QPOS
    mujoco.mj_forward(env.model, env.data)
    env_ideal.data.qpos[:7] = HORIZONTAL_HOME_QPOS
    mujoco.mj_forward(env_ideal.model, env_ideal.data)
    r_com = env.sensors.read(env.model, env.data, rng=None)
    r_id = env_ideal.sensors.read(env_ideal.model, env_ideal.data, rng=None)
    R_F = env.data.site_xmat[ft_site_id].reshape(3, 3)
    expected_t_com = np.cross(R_F @ (m_true * np.array([0.0, 0.0, 0.02])), g)
    assert np.linalg.norm(expected_t_com) > 1e-2
    assert np.allclose(r_com.wrench_ft[:3] - r_id.wrench_ft[:3], 0.0, atol=1e-12)
    assert np.allclose(r_com.wrench_ft[3:] - r_id.wrench_ft[3:], expected_t_com, atol=1e-6)


def test_strict_is_inserted_orientation_and_illegal_collision_detection() -> None:
    """Reject tilted (>3°) / yawed (>5°) seated pegs and detect illegal floor/stand/adapter contacts."""
    # 1. Tilt tolerance check: rod with 2 mm clearance lets peg sit physically at 4 deg tilt inside hole.
    wp_rod_wide = rod_insert(clearance=0.002)
    env_rod = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(workpiece=wp_rod_wide),
    )
    env_rod.reset(offset=(0.0, 0.0, 0.0, math.radians(4.0), 0.0, 0.0))
    mouth_p = env_rod.data.site_xpos[env_rod._mouth_site_id].copy()
    R_m = env_rod.data.site_xmat[env_rod._mouth_site_id].reshape(3, 3).copy()
    q_in, pe, re, _, _ = _solve_tip_ik(
        env_rod.model, env_rod.data, mouth_p - 0.0245 * R_m[:, 2], R_m, env_rod.data.qpos[:7], wp_rod_wide.exposed_length
    )
    assert pe < 1e-4 and re < 1e-3
    # Keep robot vertical (tilt_error = 4 deg relative to tilted socket mouth).
    R_vert = np.eye(3, dtype=np.float64)
    q_vert, pe2, re2, _, _ = _solve_tip_ik(
        env_rod.model, env_rod.data, mouth_p - 0.0245 * R_m[:, 2], R_vert, env_rod.data.qpos[:7], wp_rod_wide.exposed_length
    )
    assert pe2 < 1e-4 and re2 < 1e-3
    env_rod.data.qpos[:7] = q_vert
    mujoco.mj_forward(env_rod.model, env_rod.data)
    info_tilt = env_rod.get_info()
    assert info_tilt["insertion_depth"] >= 0.95 * wp_rod_wide.hole_depth
    assert info_tilt["lateral_error"] <= wp_rod_wide.clearance + 0.0005
    assert info_tilt["tilt_error_rad"] > math.radians(3.5)
    assert info_tilt["is_inserted"] is False

    # Aligned at the same depth succeeds.
    env_rod.data.qpos[:7] = q_in
    mujoco.mj_forward(env_rod.model, env_rod.data)
    assert env_rod.get_info()["is_inserted"] is True

    # 2. Rect yaw tolerance check (symmetry=2 defaults to 5 deg): 7 deg yaw must fail is_inserted.
    wp_rect_wide = peg_insert_rect(clearance=0.002)
    env_rect = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(workpiece=wp_rect_wide),
    )
    env_rect.reset(offset=(0.0, 0.0, 0.0, 0.0, 0.0, math.radians(7.0)))
    mouth_r = env_rect.data.site_xpos[env_rect._mouth_site_id].copy()
    R_mr = env_rect.data.site_xmat[env_rect._mouth_site_id].reshape(3, 3).copy()
    q_yaw_bad, pe3, re3, _, _ = _solve_tip_ik(
        env_rect.model, env_rect.data, mouth_r - 0.0245 * R_mr[:, 2], R_vert, env_rect.data.qpos[:7], wp_rect_wide.exposed_length
    )
    assert pe3 < 1e-4 and re3 < 1e-3
    env_rect.data.qpos[:7] = q_yaw_bad
    mujoco.mj_forward(env_rect.model, env_rect.data)
    info_yaw = env_rect.get_info()
    assert info_yaw["insertion_depth"] >= 0.95 * wp_rect_wide.hole_depth
    assert info_yaw["yaw_error_rad"] > math.radians(6.5)
    assert info_yaw["is_inserted"] is False

    # 3. Illegal collision detection: pushing adapter against socket side increments count.
    env_col = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(
            workpiece=rod_insert(),
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
            disable_arm_collisions=False,
        ),
    )
    # Offset socket laterally by +0.032 m (dv) so socket_plate spans y in [7, 57] mm:
    # the peg (r=4 mm) clears it cleanly while adapter_collet (r=11 mm) collides with socket_plate.
    obs_c = env_col.reset(offset=(0.0, 0.032, 0.0))
    assert env_col.get_info()["illegal_collision_count"] == 0
    p0_c = obs_c.tcp_pos.copy()
    q0_c = obs_c.tcp_quat.copy()
    R_T = _quat_to_mat(obs_c.nominal_hole_quat)  # type: ignore[arg-type]
    p_crash = obs_c.nominal_hole_pos - 0.015 * R_T[:, 2]  # type: ignore[operator]
    for k in range(70):
        alpha = min(1.0, (k + 1) / 60.0)
        obs_c, info_c = env_col.step(
            ActionCommand(mode="pose", pos=(1.0 - alpha) * p0_c + alpha * p_crash, quat=q0_c)
        )
    assert info_c["illegal_collision_count"] > 0

    # 3b. Fixture stand collision check: driving peg into the static worldbody backing plate increments count.
    env_stand = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(
            workpiece=rod_insert(),
            nominal_socket_pos=HORIZONTAL_SOCKET_POS,
            nominal_socket_quat=HORIZONTAL_SOCKET_QUAT,
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
            disable_arm_collisions=False,
        ),
    )
    obs_s = env_stand.reset(offset=(0.0, 0.10, 0.0))
    assert env_stand.get_info()["illegal_collision_count"] == 0
    p0_s = obs_s.tcp_pos.copy()
    q0_s = obs_s.tcp_quat.copy()
    p_stand = obs_s.nominal_hole_pos - 0.060 * R_T[:, 2]  # type: ignore[operator]
    for k in range(80):
        alpha = min(1.0, (k + 1) / 65.0)
        obs_s, info_s = env_stand.step(
            ActionCommand(mode="pose", pos=(1.0 - alpha) * p0_s + alpha * p_stand, quat=q0_s)
        )
    assert info_s["illegal_collision_count"] > 0

    # 4. Floor collision bitmask check: with disable_arm_collisions=False, floor has (1, 3) and peg collides.
    floor_id = mujoco.mj_name2id(env_col.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert (int(env_col.model.geom_contype[floor_id]), int(env_col.model.geom_conaffinity[floor_id])) == (1, 3)
    env_floor = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(
            workpiece=rod_insert(),
            nominal_socket_pos=(0.80, 0.40, 0.0005),  # out of the way
            disable_arm_collisions=False,
        ),
    )
    obs_f = env_floor.reset(offset=(0.0, 0.0, 0.0))
    p_below_floor = np.array([0.45, 0.0, 0.01], dtype=np.float64)
    for _ in range(40):
        obs_f, info_f = env_floor.step(ActionCommand(mode="pose", pos=p_below_floor, quat=obs_f.tcp_quat))
    assert info_f["illegal_collision_count"] > 0


class _HoldPolicy(BasePolicy):
    def __init__(self) -> None:
        self._p: np.ndarray | None = None
        self._q: np.ndarray | None = None

    def reset(self, obs) -> None:
        self._p = obs.tcp_pos.copy()
        self._q = obs.tcp_quat.copy()

    def act(self, obs) -> ActionCommand:
        assert self._p is not None and self._q is not None
        return ActionCommand(mode="pose", pos=self._p.copy(), quat=self._q.copy())


def test_6dof_benchmark_runner_plotter_and_csv_smoke(tmp_path: Path) -> None:
    """Smoke-test resolve_scenarios('6dof'/'all'), 3/6-tuple offsets, trace rotation, CSV, and plotting."""
    sc_6dof = make_6dof_ladder()
    assert len(sc_6dof) == 6
    assert [s.name for s in sc_6dof] == [
        "horizontal_rod",
        "tilted_30deg_rod",
        "rod_tilt_3deg",
        "rect_yaw_15deg",
        "horizontal_payload_err",
        "horizontal_rect_6dof",
    ]
    assert len(resolve_scenarios("6dof")) == 6
    assert len(resolve_scenarios("all")) == 13

    by_name = {s.name: s for s in sc_6dof}
    off_3 = generate_offsets(by_name["horizontal_rod"], num_episodes=3, seed=5)
    off_6 = generate_offsets(by_name["horizontal_rect_6dof"], num_episodes=3, seed=5)
    assert all(len(o) == 3 for o in off_3)
    assert all(len(o) == 6 for o in off_6)

    sc_smoke_h = replace(by_name["horizontal_rect_6dof"], max_duration_s=0.16)
    sc_smoke_t = replace(by_name["tilted_30deg_rod"], max_duration_s=0.16)
    hold_spec = PolicySpec(name="hold", label="Hold", factory=lambda _w, _s: _HoldPolicy())
    runner = BenchmarkRunner(
        policies=[hold_spec],
        controllers=[DEFAULT_CONTROLLERS["impedance"]],
        scenarios=[sc_smoke_h, sc_smoke_t],
        num_episodes=2,
        seed=9,
        verbose=False,
    )
    report = runner.run()
    assert len(report.episodes) == 4
    assert len(report.traces) == 2

    tr_h = report.traces[("horizontal_rect_6dof", "hold", "impedance")]
    assert tr_h.nominal_hole_quat is not None
    assert tr_h.wrench_task is not None
    assert tr_h.wrench_task.shape == tr_h.wrench_ft.shape
    assert len(report.trace_offsets_mm["horizontal_rect_6dof"]) == 6

    # Check wrench_task == R_T^T @ wrench_ft for horizontal pose.
    R_T = _quat_to_mat(tr_h.nominal_hole_quat)
    assert np.allclose(tr_h.wrench_task[:, :3], tr_h.wrench_ft[:, :3] @ R_T, atol=1e-10)

    ep_csv, sum_csv = report.save_csvs(tmp_path)
    with ep_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    for col in ("offset_dz_mm", "offset_droll_deg", "offset_dpitch_deg", "final_tilt_err_deg", "illegal_collisions"):
        assert col in rows[0]

    ladder_png = plot_difficulty_ladder(report, tmp_path / "ladder_6dof.png")
    trace_png = plot_6d_ft_trace(
        report.traces_for_scenario("horizontal_rect_6dof"),
        sc_smoke_h,
        report.trace_offsets_mm["horizontal_rect_6dof"],
        tmp_path / "ft_trace_horizontal_rect_6dof.png",
    )
    for p in (ep_csv, sum_csv, ladder_png, trace_png):
        assert p.exists() and p.stat().st_size > 500


def test_trace_records_tip_position_and_pure_yaw_task_frame_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify EpisodeTrace.xy_rel_mm tracks peg tip (not TCP) and pure-yaw plot uses task frame."""
    wp = rod_insert()
    L_exp = wp.exposed_length
    tilt_rad = math.radians(5.0)
    # Place TCP shifted laterally so the tilted peg tip sits dead-center on nominal mouth (0, 0).
    # R_tcp = R_y(5 deg) @ R_y(180 deg) = R_y(185 deg).
    q_tcp = rotvec_to_quat(np.array([0.0, math.pi + tilt_rad, 0.0]))
    nominal_pos = np.array([0.485, 0.0, 0.060], dtype=np.float64)
    nominal_yaw_quat = rotvec_to_quat(np.array([0.0, 0.0, math.pi / 2.0]))
    R_T = _quat_to_mat(nominal_yaw_quat)
    tcp_pos = nominal_pos - quat_rotate_z(q_tcp, L_exp)
    # Confirm TCP itself is displaced by ~L_exp * sin(5 deg) ≈ 3.05 mm while tip is at (0, 0).
    tcp_rel_T = R_T.T @ (tcp_pos - nominal_pos)
    assert float(np.linalg.norm(tcp_rel_T[:2])) > 0.0028

    class _TiltedStubEnv:
        dt = 0.02

        def __init__(self) -> None:
            self._t = 0.0

        def _obs(self) -> Observation:
            return Observation(
                q=np.zeros(7),
                dq=np.zeros(7),
                tau_measured=np.zeros(7),
                tcp_pos=tcp_pos.copy(),
                tcp_quat=q_tcp.copy(),
                tcp_vel=np.zeros(6),
                wrench_ft=np.array([1.0, 2.0, 3.0, 0.01, 0.02, 0.03], dtype=np.float64),
                wrench_jac=np.array([1.0, 2.0, 3.0, 0.01, 0.02, 0.03], dtype=np.float64),
                nominal_hole_pos=nominal_pos.copy(),
                nominal_hole_quat=nominal_yaw_quat.copy(),
                time=self._t,
            )

        def reset(self, offset=None, seed=None) -> Observation:
            self._t = 0.0
            return self._obs()

        def get_info(self) -> dict:
            return {
                "actuation_mode": "torque",
                "insertion_depth": 0.0,
                "lateral_error": 0.0,
                "yaw_error_rad": 0.0,
                "tilt_error_rad": tilt_rad,
                "is_inserted": False,
                "step_peak_contact_force": 3.74,
                "episode_peak_contact_force": 3.74,
                "illegal_collision_count": 0,
            }

        def step(self, cmd: ActionCommand):
            self._t += self.dt
            return self._obs(), self.get_info()

    sc = ScenarioConfig(name="pure_yaw_stub", description="stub", workpiece=wp, max_duration_s=0.06)
    p_spec = PolicySpec(name="hold", label="Hold", factory=lambda _w, _s: _HoldPolicy())
    c_spec = DEFAULT_CONTROLLERS["impedance"]
    runner = BenchmarkRunner(
        policies=[p_spec], controllers=[c_spec], scenarios=[sc], num_episodes=1, verbose=False
    )
    _, trace = runner._run_episode(
        env=_TiltedStubEnv(),  # type: ignore[arg-type]
        policy=_HoldPolicy(),
        scenario=sc,
        policy_spec=p_spec,
        ctrl_spec=c_spec,
        episode_idx=0,
        episode_seed=0,
        offset=(0.0, 0.0, 0.0),
        record_trace=True,
    )
    assert trace is not None
    # Tip sits at nominal hole center -> xy_rel_mm must be (0, 0), NOT TCP offset (~3.05 mm).
    assert np.allclose(trace.xy_rel_mm, 0.0, atol=1e-6)
    assert trace.wrench_task is not None
    expected_w_T = np.concatenate(
        [R_T.T @ trace.wrench_ft[0, :3], R_T.T @ trace.wrench_ft[0, 3:]]
    )
    assert np.allclose(trace.wrench_task[0], expected_w_T, atol=1e-10)

    # Confirm plot_6d_ft_trace detects pure-yaw rotated frame and uses (u, v) + Fu/Fv/Fn + Tu/Tv/Tn.
    from matplotlib.figure import Figure

    captured: list[Figure] = []
    orig_savefig = Figure.savefig

    def _spy_savefig(self, *args, **kwargs):
        captured.append(self)
        return orig_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)
    out_png = plot_6d_ft_trace(
        {"Hold · Impedance": trace},
        sc,
        (0.0, 0.0, 0.0),
        tmp_path / "pure_yaw_trace.png",
    )
    assert out_png.exists() and out_png.stat().st_size > 500
    assert len(captured) == 1
    axes = captured[0].axes
    assert axes[0].get_xlabel() == "Relative Tip u [mm]"
    assert axes[0].get_ylabel() == "Relative Tip v [mm]"
    f_leg = [t.get_text() for t in axes[2].get_legend().get_texts()]
    t_leg = [t.get_text() for t in axes[3].get_legend().get_texts()]
    assert {"Fu", "Fv", "Fn"}.issubset(set(f_leg))
    assert {"Tu", "Tv", "Tn"}.issubset(set(t_leg))
