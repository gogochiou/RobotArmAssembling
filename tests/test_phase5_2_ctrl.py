"""Phase 5.2 verification tests: SE(3) math, TaskFrame, inertia-shaped impedance, Exact Active RCC, and Adaptive DLS."""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np
import pytest

from controllers import (
    ActionCommand,
    DiffIKConfig,
    DiffIKController,
    TaskFrame,
    TaskImpedanceConfig,
    TaskSpaceImpedanceController,
    mat_to_quat,
    quat_to_mat,
    skew,
    swing_twist_axis,
)
from controllers.math_utils import (
    get_arm_indices,
    get_site_jacobian,
    get_site_pose,
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    quat_rotate_z,
    rotvec_to_quat,
)
from envs import BaseArmEnv
from eval import DEFAULT_CONTROLLERS
from planning import Waypoint
from policies import WaypointFollowerPolicy
from sim import (
    ARM_JOINT_NAMES,
    HOME_QPOS,
    HORIZONTAL_HOME_QPOS,
    HORIZONTAL_MOUTH_POS,
    HORIZONTAL_SOCKET_QUAT,
    TCP_SITE,
    TILTED_30_MOUTH_POS,
    TILTED_30_SOCKET_QUAT,
    PandaSceneConfig,
    build_panda_model,
)


def test_math_utils_so3_and_swing_twist_degeneracy() -> None:
    """Verify quat_to_mat, mat_to_quat, skew, and swing_twist_axis (including 180-deg swing)."""
    rng = np.random.default_rng(7)
    for _ in range(15):
        rv = rng.uniform(-2.0, 2.0, size=3)
        q = rotvec_to_quat(rv)
        R = quat_to_mat(q)
        mju_R = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mju_R, q)
        assert np.allclose(R, mju_R.reshape(3, 3), atol=1e-12)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)

        q_rt = mat_to_quat(R)
        assert abs(float(np.dot(q, q_rt))) > 1.0 - 1e-12

        a = rng.normal(size=3)
        b = rng.normal(size=3)
        assert np.allclose(skew(a) @ b, np.cross(a, b), atol=1e-12)
        assert np.allclose(skew(a).T, -skew(a), atol=1e-12)

    # Swing-twist extraction along arbitrary oblique unit axis.
    axis = np.array([1.0, -2.0, 2.0], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    perp = np.cross(axis, np.array([1.0, 0.0, 0.0]))
    perp /= np.linalg.norm(perp)
    twist_angle = math.radians(37.0)
    q_swing = rotvec_to_quat(math.radians(25.0) * perp)
    q_twist = rotvec_to_quat(twist_angle * axis)
    q_comp = quat_mul(q_swing, q_twist)
    q_ext = swing_twist_axis(q_comp, axis)
    # Reconstructed twist angle matches exact twist_angle.
    ext_err = np.linalg.norm(quat_error_rotvec(q_twist, q_ext))
    assert ext_err < 1e-10

    # 180-deg pure swing orthogonal to axis must not produce NaN and returns identity.
    q_180_swing = rotvec_to_quat(math.pi * perp)
    q_deg = swing_twist_axis(q_180_swing, axis)
    assert np.all(np.isfinite(q_deg))
    assert np.allclose(q_deg, [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_task_frame_geometry_and_wrench_transport() -> None:
    """Verify all TaskFrame transforms, swing-twist composition, tip-pivot, and wrench signs."""
    L_exp = 0.035
    tf_h = TaskFrame(HORIZONTAL_MOUTH_POS, HORIZONTAL_SOCKET_QUAT)
    assert np.allclose(tf_h.z_axis, [-1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(tf_h.target_tcp_R[:, 2], [1.0, 0.0, 0.0], atol=1e-12)

    p_hover = tf_h.hover_tcp_pos(L_exp, 0.040)
    assert np.allclose(p_hover, [0.55 - 0.075, 0.0, 0.55], atol=1e-12)

    # Round-trip position and vector transforms.
    p_T = np.array([0.004, -0.003, 0.012])
    assert np.allclose(tf_h.world_to_task_pos(tf_h.task_to_world_pos(p_T)), p_T, atol=1e-12)
    v_T = np.array([1.2, -3.4, 5.6])
    assert np.allclose(tf_h.world_to_task_vec(tf_h.task_to_world_vec(v_T)), v_T, atol=1e-12)

    # Swing x Twist + tip-pivot keeps tip invariant at desired tip_pos_T.
    tf_obl = TaskFrame(TILTED_30_MOUTH_POS, TILTED_30_SOCKET_QUAT)
    q_tcp_st = tf_obl.compose_swing_twist_tcp_quat(0.08, -0.05, 0.25)
    p_tip_T = np.array([0.002, -0.001, 0.005])
    p_tcp_W = tf_obl.tip_pivot_tcp_pos(p_tip_T, q_tcp_st, L_exp)
    p_tip_check = tf_obl.tip_pos_world(p_tcp_W, q_tcp_st, L_exp)
    assert np.allclose(tf_obl.world_to_task_pos(p_tip_check), p_tip_T, atol=1e-12)

    # Wrench transport sign check: normal force fn=+10 N at tip along +z_T pushed at offset rho_u=+4 mm.
    # At tip: tau_tip = [rho_u, 0, 0] x [0, 0, fn] = [0, -rho_u * fn, 0] = [0, -0.04, 0] in F_T.
    f_T = np.array([0.0, 0.0, 10.0])
    f_W = tf_h.task_to_world_vec(f_T)
    rho_W = tf_h.task_to_world_vec(np.array([0.004, 0.0, 0.0]))
    q_tcp = tf_h.target_tcp_quat
    r_tcp_to_tip = quat_rotate_z(q_tcp, L_exp)
    tau_tcp_W = np.cross(r_tcp_to_tip + rho_W, f_W)
    w_tcp_W = np.concatenate([f_W, tau_tcp_W])
    w_tip_T = tf_h.wrench_world_tcp_to_tip_task(w_tcp_W, q_tcp, L_exp)
    assert np.allclose(w_tip_T[:3], [0.0, 0.0, 10.0], atol=1e-12)
    assert np.allclose(w_tip_T[3:], [0.0, -0.04, 0.0], atol=1e-12)

    # Peg axial torque projects onto +z_tip = -z_tcp.
    tau_tip_W = tf_h.task_to_world_vec(np.array([0.01, -0.02, 0.05]))
    w_tip_W = np.concatenate([f_W, tau_tip_W])
    assert math.isclose(tf_h.peg_axial_torque(w_tip_W, q_tcp), 0.05, abs_tol=1e-12)


@pytest.mark.parametrize("damping_mode", ["unit_mass", "inertia_shaped"])
def test_task_frame_rotation_invariance_anisotropic_stiffness(damping_mode: str) -> None:
    """Pure displacement along z_T / x_T yields world force strictly parallel to that axis (< 1e-9 N)."""
    model, data = build_panda_model(PandaSceneConfig(actuation_mode="torque"))
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    _, dof_ids, _, _ = get_arm_indices(model, ARM_JOINT_NAMES)
    pos0, quat0 = get_site_pose(model, data, tcp_id)
    J = get_site_jacobian(model, data, tcp_id, dof_ids)
    # Solve expected joint torques -> recover Cartesian force via pseudoinverse (J^T)^+ tau.
    jjt_inv_j = np.linalg.solve(J @ J.T + 1e-12 * np.eye(6), J)

    rng = np.random.default_rng(101)
    stiff_T = np.array([200.0, 200.0, 1000.0, 30.0, 30.0, 50.0], dtype=np.float64)
    eps = 0.004  # 4 mm

    ctrl = TaskSpaceImpedanceController(
        TaskImpedanceConfig(
            damping_mode=damping_mode,  # type: ignore[arg-type]
            posture_kp=0.0,
            leash_pos=0.05,
        )
    )
    ctrl.reset(model, data)

    for _ in range(8):
        q_T = quat_normalize(rng.normal(size=4))
        R_T = quat_to_mat(q_T)

        # Pure axial displacement along +z_T.
        cmd_z = ActionCommand(
            mode="pose",
            pos=pos0 + eps * R_T[:, 2],
            quat=quat0.copy(),
            stiffness=stiff_T,
            task_quat=q_T,
        )
        ctrl.on_policy_step(model, data, cmd_z)
        tau_z = ctrl.compute_ctrl(model, data, cmd_z)
        w_z = jjt_inv_j @ tau_z
        f_z_T = R_T.T @ w_z[:3]
        assert np.allclose(f_z_T, [0.0, 0.0, 1000.0 * eps], atol=1e-9)
        assert np.allclose(w_z[3:], 0.0, atol=1e-9)

        # Pure lateral displacement along +x_T.
        cmd_x = ActionCommand(
            mode="pose",
            pos=pos0 + eps * R_T[:, 0],
            quat=quat0.copy(),
            stiffness=stiff_T,
            task_quat=q_T,
        )
        ctrl.on_policy_step(model, data, cmd_x)
        tau_x = ctrl.compute_ctrl(model, data, cmd_x)
        w_x = jjt_inv_j @ tau_x
        f_x_T = R_T.T @ w_x[:3]
        assert np.allclose(f_x_T, [200.0 * eps, 0.0, 0.0], atol=1e-9)
        assert np.allclose(w_x[3:], 0.0, atol=1e-9)


def test_dynamic_nullspace_inertia_shaped_smoothness_singularity_and_speed() -> None:
    """Verify MuJoCo 4.2 mj_fullM fix, smooth D_W across sweeps, bounded OSIM, overshoot < 5%, and < 0.2 ms."""
    cfg = TaskImpedanceConfig(
        damping_mode="inertia_shaped",
        inertia_zeta=0.9,
        inertia_trans_max=30.0,
        inertia_rot_max=3.0,
        nullspace="dynamic",
        posture_kp=10.0,
    )
    ctrl = TaskSpaceImpedanceController(cfg)

    for q_start in (HOME_QPOS, HORIZONTAL_HOME_QPOS):
        model, data = build_panda_model(
            PandaSceneConfig(actuation_mode="torque", initial_qpos=tuple(float(v) for v in q_start))
        )
        ctrl.reset(model, data)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        pos0, quat0 = get_site_pose(model, data, tcp_id)
        cmd = ActionCommand(mode="pose", pos=pos0 + np.array([0.005, -0.003, 0.004]), quat=quat0)
        ctrl.on_policy_step(model, data, cmd)
        tau = ctrl.compute_ctrl(model, data, cmd)
        assert np.all(np.isfinite(tau))

        # Single-step runtime benchmark (< 0.2 ms mean over 500 calls).
        for _ in range(30):
            ctrl.compute_ctrl(model, data, cmd)
        t0 = time.perf_counter()
        for _ in range(500):
            ctrl.compute_ctrl(model, data, cmd)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
        assert dt_ms < 0.2, f"Single-step compute_ctrl too slow: {dt_ms:.4f} ms >= 0.2 ms"

    # Continuous joint sweep smoothness (no eigenvalue-crossing torque spike).
    model, data = build_panda_model(PandaSceneConfig(actuation_mode="torque"))
    ctrl.reset(model, data)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    _, dof_ids, _, _ = get_arm_indices(model, ARM_JOINT_NAMES)
    taus = []
    for a in np.linspace(-0.35, 0.35, 120):
        data.qpos[:7] = HORIZONTAL_HOME_QPOS + a * np.array([0.2, -0.2, 0.15, 0.3, -0.25, 0.2, 0.1])
        data.qvel[:7] = np.array([0.1, -0.1, 0.05, 0.08, -0.1, 0.07, 0.03])
        mujoco.mj_forward(model, data)
        pos, quat = get_site_pose(model, data, tcp_id)
        cmd = ActionCommand(mode="pose", pos=pos + np.array([0.003, 0.0, 0.0]), quat=quat)
        ctrl.on_policy_step(model, data, cmd)
        taus.append(ctrl.compute_ctrl(model, data, cmd))
    taus_arr = np.asarray(taus)
    diffs = np.linalg.norm(np.diff(taus_arr, axis=0), axis=1)
    assert np.all(np.isfinite(taus_arr))
    assert float(np.max(diffs)) < 3.0 * float(np.median(diffs)) + 0.2

    # Near-singularity OSIM clamping verification (stretched arm: joint4 near 0 limit).
    data.qpos[:7] = np.array([0.0, 0.5, 0.0, -0.10, 0.0, 0.5, 0.0])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, M_full)
    M = M_full[np.ix_(dof_ids, dof_ids)]
    M = 0.5 * (M + M.T)
    J = get_site_jacobian(model, data, tcp_id, dof_ids)
    lam, D_W = ctrl._compute_osim_and_damping(M, J, np.diag(ctrl._K))
    assert np.all(np.isfinite(lam)) and np.all(np.isfinite(D_W))
    assert float(np.max(np.linalg.eigvalsh(lam[:3, :3]))) <= cfg.inertia_trans_max + 1e-6
    assert float(np.max(np.linalg.eigvalsh(lam[3:, 3:]))) <= cfg.inertia_rot_max + 1e-6

    # Step response overshoot < 5% at both HOME_QPOS and HORIZONTAL_HOME_QPOS.
    for q_start, step_vec in (
        (HOME_QPOS, np.array([0.0, 0.0, 0.015])),
        (HORIZONTAL_HOME_QPOS, np.array([0.015, 0.0, 0.0])),
    ):
        env = BaseArmEnv(
            controller=TaskSpaceImpedanceController(
                TaskImpedanceConfig(
                    damping_mode="inertia_shaped",
                    inertia_zeta=0.9,
                    nullspace="dynamic",
                    posture_kp=5.0,
                )
            ),
            scene_cfg=PandaSceneConfig(
                actuation_mode="torque", initial_qpos=tuple(float(v) for v in q_start)
            ),
        )
        obs = env.reset()
        p0, q0 = obs.tcp_pos.copy(), obs.tcp_quat.copy()
        p_tgt = p0 + step_vec
        step_dir = step_vec / np.linalg.norm(step_vec)
        step_len = float(np.linalg.norm(step_vec))
        projs = []
        for _ in range(75):  # 1.5 s
            obs, _ = env.step(ActionCommand(mode="pose", pos=p_tgt, quat=q0))
            projs.append(float(np.dot(obs.tcp_pos - p0, step_dir)))
        overshoot = (max(projs) - step_len) / step_len
        assert overshoot < 0.05, f"Step overshoot {overshoot*100:.2f}% >= 5%"
        assert abs(projs[-1] - step_len) < 0.001


def test_exact_active_rcc_zero_parasitic_forces_and_feedforward_mapping() -> None:
    """Pure 8° rotation about tip gives < 1e-6 N parasitic force; lateral tip shift gives zero tip torque."""
    L_exp = 0.035
    o_local = np.array([0.0, 0.0, L_exp], dtype=np.float64)
    ctrl = TaskSpaceImpedanceController(
        TaskImpedanceConfig(
            use_active_rcc=True,
            default_compliance_offset_local=(0.0, 0.0, L_exp),
            damping_mode="inertia_shaped",
            nullspace="dynamic",
            posture_kp=0.0,
            leash_pos=0.05,
            leash_rot=0.5,
        )
    )
    model, data = build_panda_model(
        PandaSceneConfig(
            actuation_mode="torque",
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
        )
    )
    ctrl.reset(model, data)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    _, dof_ids, _, _ = get_arm_indices(model, ARM_JOINT_NAMES)
    pos, quat = get_site_pose(model, data, tcp_id)
    J_tcp = get_site_jacobian(model, data, tcp_id, dof_ids)
    r_W = quat_to_mat(quat) @ o_local
    p_tip = pos + r_W
    S = np.eye(6, dtype=np.float64)
    S[:3, 3:] = -skew(r_W)
    J_tip = S @ J_tcp
    pinv_tip_T = np.linalg.solve(J_tip @ J_tip.T + 1e-12 * np.eye(6), J_tip)

    # 1. Pure 8-deg rotation about peg tip -> zero linear force (< 1e-6 N).
    q_ref = quat_normalize(quat_mul(rotvec_to_quat(np.array([0.0, math.radians(8.0), 0.0])), quat))
    p_tcp_ref = p_tip - quat_to_mat(q_ref) @ o_local
    cmd_rot = ActionCommand(mode="pose", pos=p_tcp_ref, quat=q_ref, task_quat=HORIZONTAL_SOCKET_QUAT)
    ctrl.on_policy_step(model, data, cmd_rot)
    tau_rot = ctrl.compute_ctrl(model, data, cmd_rot)
    w_tip_rot = pinv_tip_T @ tau_rot
    assert float(np.linalg.norm(w_tip_rot[:3])) < 1e-6, (
        f"Parasitic axial/linear force at tip: {w_tip_rot[:3]}"
    )
    assert float(np.linalg.norm(w_tip_rot[3:])) > 0.5

    # 2. Pure lateral tip displacement (q_ref == quat) -> zero parasitic torque about tip (< 1e-9 N*m).
    dx_tip = np.array([0.0, 0.006, 0.0])
    cmd_lat = ActionCommand(mode="pose", pos=pos + dx_tip, quat=quat, task_quat=HORIZONTAL_SOCKET_QUAT)
    ctrl.on_policy_step(model, data, cmd_lat)
    tau_lat = ctrl.compute_ctrl(model, data, cmd_lat)
    w_tip_lat = pinv_tip_T @ tau_lat
    assert float(np.linalg.norm(w_tip_lat[:3])) > 1.0
    assert float(np.linalg.norm(w_tip_lat[3:])) < 1e-9, (
        f"Parasitic torque about tip: {w_tip_lat[3:]}"
    )

    # 3. TCP feedforward wrench maps strictly through J_tcp^T (not J_tip^T).
    f_ff = np.array([1.5, -2.0, 3.0, 0.02, -0.01, 0.03], dtype=np.float64)
    cmd_ff = ActionCommand(
        mode="pose",
        pos=pos.copy(),
        quat=quat.copy(),
        wrench=f_ff,
        task_quat=HORIZONTAL_SOCKET_QUAT,
    )
    ctrl.on_policy_step(model, data, cmd_ff)
    tau_ff = ctrl.compute_ctrl(model, data, cmd_ff)
    assert np.allclose(tau_ff, J_tcp.T @ f_ff, atol=1e-10)


@pytest.mark.parametrize(
    "ctrl_factory",
    [
        lambda lt, ly: TaskSpaceImpedanceController(TaskImpedanceConfig(lock_tilt=lt, lock_yaw=ly)),
        lambda lt, ly: DiffIKController(DiffIKConfig(lock_tilt=lt, lock_yaw=ly)),
    ],
)
def test_task_frame_lock_tilt_and_lock_yaw_horizontal(ctrl_factory) -> None:
    """lock_tilt allows only z_T twist; lock_yaw allows only x_T/y_T tilt on horizontal TaskFrame."""
    tf = TaskFrame(HORIZONTAL_MOUTH_POS, HORIZONTAL_SOCKET_QUAT)
    R_T = tf.R
    model, data = build_panda_model(
        PandaSceneConfig(
            actuation_mode=ctrl_factory(True, False).actuation_mode,
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
        )
    )
    drot_mixed_T = np.array([0.05, -0.04, 0.08], dtype=np.float64)
    drot_W = R_T @ drot_mixed_T

    # lock_tilt=True, lock_yaw=False -> zero u/v tilt, keep n twist about z_T.
    c_tilt = ctrl_factory(True, False)
    c_tilt.reset(model, data)
    c_tilt.on_policy_step(
        model, data, ActionCommand(mode="delta_pose", delta_rotvec=drot_W, task_quat=tf.quat)
    )
    err_T_tilt = R_T.T @ quat_error_rotvec(c_tilt._q_ref, tf.target_tcp_quat)  # type: ignore[arg-type]
    assert np.allclose(err_T_tilt[:2], 0.0, atol=1e-6)
    assert abs(err_T_tilt[2] - 0.08) < 1e-4

    # lock_tilt=False, lock_yaw=True -> zero n twist, keep u/v tilt.
    c_yaw = ctrl_factory(False, True)
    c_yaw.reset(model, data)
    c_yaw.on_policy_step(
        model, data, ActionCommand(mode="delta_pose", delta_rotvec=drot_W, task_quat=tf.quat)
    )
    err_T_yaw = R_T.T @ quat_error_rotvec(c_yaw._q_ref, tf.target_tcp_quat)  # type: ignore[arg-type]
    assert abs(err_T_yaw[2]) < 1e-4
    assert np.allclose(err_T_yaw[:2], [0.05, -0.04], atol=1e-3)


def test_adaptive_dls_and_joint_limit_avoidance() -> None:
    """Verify Adaptive DLS increases damping near singularity and joint-limit repulsion activates in margin."""
    # 1. DiffIK Adaptive DLS near singularity (joint4 = -0.10 -> small sigma_min).
    model, data = build_panda_model(PandaSceneConfig(actuation_mode="position"))
    q_sing = np.array([0.0, 0.5, 0.0, -0.10, 0.0, 0.5, 0.0])
    data.qpos[:7] = q_sing
    mujoco.mj_forward(model, data)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    pos_s, quat_s = get_site_pose(model, data, tcp_id)
    cmd_s = ActionCommand(mode="pose", pos=pos_s + np.array([0.0, 0.0, 0.01]), quat=quat_s)

    c_fixed = DiffIKController(DiffIKConfig(damping=1e-3, max_angvel=0.0, adaptive_dls_sigma0=0.0))
    c_adapt = DiffIKController(
        DiffIKConfig(damping=1e-3, max_angvel=0.0, adaptive_dls_sigma0=0.15, adaptive_dls_max_damping=0.1)
    )
    c_fixed.reset(model, data)
    c_adapt.reset(model, data)
    c_fixed.on_policy_step(model, data, cmd_s)
    c_adapt.on_policy_step(model, data, cmd_s)
    dq_fixed = c_fixed.compute_ctrl(model, data, cmd_s) - q_sing
    dq_adapt = c_adapt.compute_ctrl(model, data, cmd_s) - q_sing
    assert float(np.linalg.norm(dq_adapt)) < float(np.linalg.norm(dq_fixed))

    # Far from singularity (HOME_QPOS, sigma_min > 0.15): adaptive == fixed.
    data.qpos[:7] = HOME_QPOS
    mujoco.mj_forward(model, data)
    pos_h, quat_h = get_site_pose(model, data, tcp_id)
    cmd_h = ActionCommand(mode="pose", pos=pos_h + np.array([0.0, 0.0, 0.01]), quat=quat_h)
    c_fixed.reset(model, data)
    c_adapt.reset(model, data)
    c_fixed.on_policy_step(model, data, cmd_h)
    c_adapt.on_policy_step(model, data, cmd_h)
    assert np.allclose(
        c_fixed.compute_ctrl(model, data, cmd_h),
        c_adapt.compute_ctrl(model, data, cmd_h),
        atol=1e-12,
    )

    # 2. Joint-limit avoidance: TaskSpaceImpedance pushes joint1 negatively when near q_max.
    m_t, d_t = build_panda_model(PandaSceneConfig(actuation_mode="torque"))
    _, _, q_min, q_max = get_arm_indices(m_t, ARM_JOINT_NAMES)
    q_near_hi = HOME_QPOS.copy()
    q_near_hi[0] = q_max[0] - 0.04  # strictly inside 0.15 rad margin
    d_t.qpos[:7] = q_near_hi
    d_t.qvel[:] = 0.0
    mujoco.mj_forward(m_t, d_t)
    c_lim = TaskSpaceImpedanceController(
        TaskImpedanceConfig(posture_kp=0.0, joint_limit_avoidance_kp=20.0, joint_limit_margin=0.15)
    )
    c_lim.reset(m_t, d_t)
    p_l, q_l = get_site_pose(m_t, d_t, tcp_id)
    tau_lim = c_lim.compute_ctrl(m_t, d_t, ActionCommand(mode="pose", pos=p_l, quat=q_l))
    assert tau_lim[0] < -0.5

    # Strictly inside safe band -> zero repulsion torque.
    d_t.qpos[:7] = HOME_QPOS
    mujoco.mj_forward(m_t, d_t)
    c_lim.reset(m_t, d_t)
    p_s, q_s = get_site_pose(m_t, d_t, tcp_id)
    assert np.allclose(
        c_lim.compute_ctrl(m_t, d_t, ActionCommand(mode="pose", pos=p_s, quat=q_s)), 0.0, atol=1e-12
    )

    # 3. DiffIK joint-limit avoidance pushes joint1 negatively when near q_max.
    data.qpos[:7] = q_near_hi
    mujoco.mj_forward(model, data)
    c_dik_lim = DiffIKController(
        DiffIKConfig(
            nullspace_kn=(0.0,) * 7,
            joint_limit_avoidance_kn=20.0,
            joint_limit_margin=0.15,
            max_angvel=0.0,
        )
    )
    c_dik_lim.reset(model, data)
    p_dl, q_dl = get_site_pose(model, data, tcp_id)
    dq_lim = c_dik_lim.compute_ctrl(model, data, ActionCommand(mode="pose", pos=p_dl, quat=q_dl)) - q_near_hi
    assert dq_lim[0] < -0.01


@pytest.mark.parametrize("ctrl_name", ["impedance_se3", "diff_ik"])
def test_horizontal_3d_multi_waypoint_tracking_accuracy(ctrl_name: str) -> None:
    """Both impedance_se3 and diff_ik track horizontal 3D pose waypoints within < 1 mm and < 1 deg."""
    ctrl = DEFAULT_CONTROLLERS[ctrl_name].factory()
    env = BaseArmEnv(
        controller=ctrl,
        scene_cfg=PandaSceneConfig(
            actuation_mode=ctrl.actuation_mode,
            initial_qpos=tuple(float(v) for v in HORIZONTAL_HOME_QPOS),
        ),
    )
    obs = env.reset()
    p0, q0 = obs.tcp_pos.copy(), obs.tcp_quat.copy()
    q_rot = quat_mul(
        rotvec_to_quat(np.array([math.radians(8.0), math.radians(-10.0), math.radians(15.0)])),
        q0,
    )
    waypoints = [
        Waypoint(pos=p0 + np.array([0.05, 0.06, -0.04]), quat=q0, duration=1.2, hold_time=0.3),
        Waypoint(pos=p0 + np.array([0.04, -0.05, 0.05]), quat=q_rot, duration=1.5, hold_time=0.6),
    ]
    policy = WaypointFollowerPolicy(waypoints=waypoints)
    policy.reset(obs)

    steps = int(math.ceil(policy.trajectory.total_duration / env.dt)) + 10
    for _ in range(steps):
        cmd = policy.act(obs)
        cmd.task_quat = np.asarray(HORIZONTAL_SOCKET_QUAT, dtype=np.float64)
        obs, _ = env.step(cmd)
        assert np.all(np.isfinite(obs.q))
        assert np.all(np.isfinite(obs.tau_measured))

    final_wp = waypoints[-1]
    assert final_wp.quat is not None
    pos_err_mm = float(np.linalg.norm(final_wp.pos - obs.tcp_pos) * 1000.0)
    rot_err_deg = float(math.degrees(np.linalg.norm(quat_error_rotvec(final_wp.quat, obs.tcp_quat))))
    assert pos_err_mm < 1.0, f"{ctrl_name} horizontal pos_err={pos_err_mm:.3f} mm >= 1.0 mm"
    assert rot_err_deg < 1.0, f"{ctrl_name} horizontal rot_err={rot_err_deg:.3f} deg >= 1.0 deg"
