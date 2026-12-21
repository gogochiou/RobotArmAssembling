"""Phase 2 verification tests: workpieces, assembly scene, F/T sensing, and AssemblyEnv."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from controllers import ActionCommand, DiffIKController, TaskSpaceImpedanceController
from envs import AssemblyEnv
from sim import (
    MOUTH_SITE,
    PEG_BITS_WELDED,
    SOCKET_BITS,
    SOCKET_BODY,
    SOLIMP,
    SOLREF,
    TIP_SITE,
    AssemblySceneConfig,
    InsertWorkpieceConfig,
    SensorNoiseConfig,
    build_assembly_model,
    peg_insert_rect,
    rod_insert,
)


def _run_scripted_descent(
    env: AssemblyEnv,
    offset: tuple[float, float, float],
    target_depth: float,
    hover_clearance: float = 0.008,
    settle_steps: int = 45,
    descent_steps: int = 80,
    dwell_steps: int = 20,
):
    """Helper to move smoothly over the nominal hole, settle, descend, and dwell."""
    obs = env.reset(offset=offset)
    q_init = obs.tcp_quat.copy()
    z_exposed = env.workpiece.exposed_length

    p_hover = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exposed + hover_clearance])
    p_target = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exposed - target_depth])

    p_start = obs.tcp_pos.copy()
    n_approach = max(1, settle_steps // 2)
    for i in range(1, settle_steps + 1):
        alpha = min(1.0, i / n_approach)
        pos = (1.0 - alpha) * p_start + alpha * p_hover
        obs, info = env.step(ActionCommand(mode="pose", pos=pos, quat=q_init))

    vz = (p_target[2] - p_hover[2]) / (descent_steps * env.dt)
    v_desc = np.array([0.0, 0.0, vz, 0.0, 0.0, 0.0], dtype=np.float64)
    for i in range(1, descent_steps + 1):
        alpha = i / descent_steps
        pos = (1.0 - alpha) * p_hover + alpha * p_target
        obs, info = env.step(ActionCommand(mode="pose", pos=pos, quat=q_init, vel=v_desc))

    ft_dwell = []
    jac_dwell = []
    for _ in range(dwell_steps):
        obs, info = env.step(ActionCommand(mode="pose", pos=p_target, quat=q_init))
        ft_dwell.append(obs.wrench_ft.copy())
        jac_dwell.append(obs.wrench_jac.copy())
        assert np.all(np.isfinite(obs.q))
        assert np.all(np.isfinite(obs.tau_measured))
        assert np.all(np.isfinite(obs.wrench_ft))
        assert np.all(np.isfinite(obs.wrench_jac))

    return obs, info, np.mean(ft_dwell, axis=0), np.mean(jac_dwell, axis=0)


@pytest.mark.parametrize(
    "workpiece_factory,expected_symmetry",
    [
        (rod_insert, 0),
        (peg_insert_rect, 2),
    ],
)
def test_workpiece_generation_and_initial_clearance(workpiece_factory, expected_symmetry) -> None:
    """Both cylindrical and rectangular workpieces compile cleanly with 3-5 cm initial gap and no penetration."""
    wp = workpiece_factory()
    assert wp.symmetry == expected_symmetry

    for mode in ("torque", "position"):
        cfg = AssemblySceneConfig(actuation_mode=mode, workpiece=wp)
        model, data = build_assembly_model(cfg)

        # Required sites and mocap socket exist.
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE)
        mouth_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MOUTH_SITE)
        socket_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, SOCKET_BODY)
        assert tip_id >= 0
        assert mouth_id >= 0
        assert socket_id >= 0
        assert model.body_mocapid[socket_id] >= 0

        # Verify tip is ~3-5 cm straight above mouth and both +z axes point upward.
        tip_pos = data.site_xpos[tip_id]
        mouth_pos = data.site_xpos[mouth_id]
        gap_z = float(tip_pos[2] - mouth_pos[2])
        assert 0.03 <= gap_z <= 0.05, f"Expected initial tip-to-mouth gap in [3, 5] cm, got {gap_z*100:.2f} cm"
        assert float(np.linalg.norm(tip_pos[:2] - mouth_pos[:2])) < 0.005

        tip_z_axis = data.site_xmat[tip_id].reshape(3, 3)[:, 2]
        mouth_z_axis = data.site_xmat[mouth_id].reshape(3, 3)[:, 2]
        assert np.allclose(tip_z_axis, [0.0, 0.0, 1.0], atol=1e-3)
        assert np.allclose(mouth_z_axis, [0.0, 0.0, 1.0], atol=1e-3)

        # No initial contacts/penetration and contact parameters applied to peg & socket geoms.
        assert data.ncon == 0

        peg_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wp_peg_0")
        plate_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wp_plate_0")
        assert peg_geom_id >= 0 and plate_geom_id >= 0
        assert (int(model.geom_contype[peg_geom_id]), int(model.geom_conaffinity[peg_geom_id])) == PEG_BITS_WELDED
        assert (int(model.geom_contype[plate_geom_id]), int(model.geom_conaffinity[plate_geom_id])) == SOCKET_BITS
        assert np.allclose(model.geom_solref[peg_geom_id], SOLREF)
        assert np.allclose(model.geom_solimp[peg_geom_id], SOLIMP)

        # Adaptive adapter collet/shaft radii strictly exceed the peg's outer cross-section.
        collet_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adapter_collet")
        shaft_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adapter_shaft")
        assert collet_id >= 0 and shaft_id >= 0
        assert model.geom_size[shaft_id, 0] > model.geom_size[collet_id, 0] >= 0.011


def test_workpiece_validation_and_cache() -> None:
    """Invalid workpiece geometry parameters fail fast, and mjfit extraction is cached per instance."""
    with pytest.raises(ValueError, match="hole_depth"):
        InsertWorkpieceConfig(hole={"type": "circle", "radius": 0.005}, hole_depth=0.0)
    with pytest.raises(ValueError, match="hole_floor"):
        InsertWorkpieceConfig(hole={"type": "circle", "radius": 0.005}, hole_floor=-0.001)
    with pytest.raises(ValueError, match="peg_chamfer"):
        InsertWorkpieceConfig(hole={"type": "circle", "radius": 0.005}, peg_chamfer=-0.001)
    with pytest.raises(ValueError, match="friction"):
        InsertWorkpieceConfig(hole={"type": "circle", "radius": 0.005}, friction=-0.1)

    wp = rod_insert()
    first = wp._extract_mjfit_geoms()
    second = wp._extract_mjfit_geoms()
    assert first is second


def test_assembly_env_rejects_actuation_mode_mismatch() -> None:
    """AssemblyEnv must raise ValueError if controller and scene_cfg actuation modes conflict."""
    with pytest.raises(ValueError, match="Actuation mode mismatch"):
        AssemblyEnv(
            controller=DiffIKController(),
            scene_cfg=AssemblySceneConfig(actuation_mode="torque"),
        )
    with pytest.raises(ValueError, match="Actuation mode mismatch"):
        AssemblyEnv(
            controller=TaskSpaceImpedanceController(),
            scene_cfg=AssemblySceneConfig(actuation_mode="position"),
        )


def test_observation_strictly_no_vision_does_not_leak_offset() -> None:
    """Observation.nominal_hole_pos/quat must stay invariant across arbitrary socket offsets."""
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(workpiece=peg_insert_rect()),
        offset_xy_range=0.006,
    )
    obs_zero = env.reset(offset=(0.0, 0.0, 0.0))
    info_zero = env.get_info()
    assert obs_zero.nominal_hole_pos is not None
    assert obs_zero.nominal_hole_quat is not None
    assert np.allclose(info_zero["socket_offset"], [0.0, 0.0, 0.0])
    assert math.isclose(info_zero["yaw_error_rad"], 0.0, abs_tol=1e-4)

    # Apply explicit large offset (dx, dy, dyaw): Observation must not change its nominal hole pose.
    explicit_offset = (0.0045, -0.0035, math.radians(22.0))
    obs_shifted = env.reset(offset=explicit_offset)
    info_shifted = env.get_info()

    assert np.allclose(obs_shifted.nominal_hole_pos, obs_zero.nominal_hole_pos, atol=1e-12)
    assert np.allclose(obs_shifted.nominal_hole_quat, obs_zero.nominal_hole_quat, atol=1e-12)
    assert np.allclose(info_shifted["socket_offset"], explicit_offset)
    assert math.isclose(info_shifted["yaw_error_rad"], math.radians(22.0), abs_tol=1e-3)

    # Confirm 180-deg symmetry folding for rectangular peg (symmetry=2): 170 deg -> 10 deg error.
    env.reset(offset=(0.0, 0.0, math.radians(170.0)))
    assert math.isclose(env.get_info()["yaw_error_rad"], math.radians(10.0), abs_tol=1e-3)

    # Confirm the actual mocap socket really moved in physics (tip_in_mouth shifted!).
    assert not np.allclose(info_shifted["tip_in_mouth"], info_zero["tip_in_mouth"], atol=1e-3)

    # Random sampling via offset=None also keeps Observation.nominal_hole_pos fixed while varying socket_offset.
    obs_rand = env.reset(offset=None, seed=42)
    info_rand = env.get_info()
    assert np.allclose(obs_rand.nominal_hole_pos, obs_zero.nominal_hole_pos, atol=1e-12)
    assert np.allclose(obs_rand.nominal_hole_quat, obs_zero.nominal_hole_quat, atol=1e-12)
    assert np.linalg.norm(info_rand["socket_offset"]) > 0.0

    # Axisymmetric rod (symmetry=0) always reports yaw_error_rad == 0.0 regardless of socket yaw.
    env_rod = AssemblyEnv(controller=TaskSpaceImpedanceController())
    env_rod.reset(offset=(0.0, 0.0, math.radians(37.0)))
    assert env_rod.get_info()["yaw_error_rad"] == 0.0


@pytest.mark.parametrize(
    "workpiece_factory",
    [rod_insert, peg_insert_rect],
)
def test_zero_offset_insertion_succeeds_for_rod_and_rect(workpiece_factory) -> None:
    """Zero-offset scripted descent reaches >= 95% depth with small lateral error for both rod and rect."""
    wp = workpiece_factory()
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        scene_cfg=AssemblySceneConfig(actuation_mode="torque", workpiece=wp),
    )
    obs, info, ft_ss, jac_ss = _run_scripted_descent(
        env,
        offset=(0.0, 0.0, 0.0),
        target_depth=wp.hole_depth + 0.005,
    )
    assert info["is_inserted"], (
        f"{wp.name} failed zero-offset insertion: depth={info['insertion_depth']*1000:.2f} mm, "
        f"lat={info['lateral_error']*1000:.3f} mm"
    )
    assert info["insertion_depth"] >= 0.95 * wp.hole_depth
    assert info["lateral_error"] <= wp.clearance + 0.0005
    # Resting on hole bottom yields positive upward Fz matching wrench_jac.
    assert ft_ss[2] > 1.0
    assert np.allclose(ft_ss[:3], jac_ss[:3], atol=0.05)
    # Substep peak contact force tracking captures at least the final steady force.
    assert info["episode_peak_contact_force"] >= info["step_peak_contact_force"]
    assert info["episode_peak_contact_force"] >= info["contact_force_norm"] - 1e-6


def test_position_diff_ik_assembly_insertion_and_contact_ft() -> None:
    """Position-mode DiffIKController succeeds at zero-offset insertion and matches ft vs jac under contact."""
    env = AssemblyEnv(controller=DiffIKController())
    assert env.scene_cfg.actuation_mode == "position"

    # 1. Zero-offset insertion succeeds cleanly.
    obs_z, info_z, _, _ = _run_scripted_descent(
        env,
        offset=(0.0, 0.0, 0.0),
        target_depth=env.workpiece.hole_depth,
    )
    assert info_z["is_inserted"], (
        f"DiffIK zero-offset insertion failed: depth={info_z['insertion_depth']*1000:.2f} mm, "
        f"lat={info_z['lateral_error']*1000:.3f} mm"
    )

    # 2. Eccentric contact yields finite non-zero tau_measured (qfrc_actuator) and consistent ft vs jac.
    obs_c, info_c, ft_c, jac_c = _run_scripted_descent(
        env,
        offset=(0.0, 0.003, 0.0),
        target_depth=0.00025,
    )
    assert not info_c["is_inserted"]
    assert info_c["ncon"] > 0
    assert info_c["episode_peak_contact_force"] > 2.0
    assert np.all(np.isfinite(obs_c.tau_measured))
    assert float(np.linalg.norm(obs_c.tau_measured)) > 0.5
    assert ft_c[2] > 2.0 and jac_c[2] > 2.0
    assert ft_c[3] < -0.005 and jac_c[3] < -0.005
    assert np.allclose(ft_c[:3], jac_c[:3], atol=0.1)
    assert np.allclose(ft_c[3:], jac_c[3:], atol=0.005)


def test_eccentric_3mm_collision_directional_ft_and_symmetry() -> None:
    """Eccentric ±3 mm collisions produce clear Fz > 0, opposite-sign bending moments, and ft/jac agreement."""
    env = AssemblyEnv(controller=TaskSpaceImpedanceController())

    _, info_px, ft_px, jac_px = _run_scripted_descent(
        env, offset=(0.003, 0.0, 0.0), target_depth=0.015
    )
    _, info_nx, ft_nx, jac_nx = _run_scripted_descent(
        env, offset=(-0.003, 0.0, 0.0), target_depth=0.015
    )
    _, info_py, ft_py, jac_py = _run_scripted_descent(
        env, offset=(0.0, 0.003, 0.0), target_depth=0.015
    )
    _, info_ny, ft_ny, jac_ny = _run_scripted_descent(
        env, offset=(0.0, -0.003, 0.0), target_depth=0.015
    )

    for info, ft, jac in (
        (info_px, ft_px, jac_px),
        (info_nx, ft_nx, jac_nx),
        (info_py, ft_py, jac_py),
        (info_ny, ft_ny, jac_ny),
    ):
        assert not info["is_inserted"]
        assert info["ncon"] > 0
        assert info["contact_force_norm"] > 2.0
        assert info["episode_peak_contact_force"] >= info["contact_force_norm"] - 1e-6
        # Upward support force Fz > 0.
        assert ft[2] > 2.0
        assert jac[2] > 2.0
        # wrench_ft and wrench_jac must agree in direction and magnitude across all 6 axes.
        assert np.allclose(ft[:3], jac[:3], atol=0.1)
        assert np.allclose(ft[3:], jac[3:], atol=0.005)

    # Opposite-sign directional bending moments:
    # dx = +3 mm -> peg hits on -X edge -> Ty > 0; dx = -3 mm -> Ty < 0.
    assert ft_px[4] > 0.005 and ft_nx[4] < -0.005
    assert jac_px[4] > 0.005 and jac_nx[4] < -0.005
    assert math.isclose(abs(ft_px[4]), abs(ft_nx[4]), rel_tol=0.25)

    # dy = +3 mm -> peg hits on -Y edge -> Tx < 0; dy = -3 mm -> Tx > 0.
    assert ft_py[3] < -0.005 and ft_ny[3] > 0.005
    assert jac_py[3] < -0.005 and jac_ny[3] > 0.005
    assert math.isclose(abs(ft_py[3]), abs(ft_ny[3]), rel_tol=0.15)


def test_chamfer_contact_produces_directional_lateral_force() -> None:
    """Contacting the 45-deg chamfer at ±1.5 mm produces opposite-sign centering lateral forces Fx."""
    env = AssemblyEnv(controller=TaskSpaceImpedanceController())

    def peak_fx_during_descent(dx: float) -> tuple[float, float]:
        obs = env.reset(offset=(dx, 0.0, 0.0))
        q_init = obs.tcp_quat.copy()
        z_exp = env.workpiece.exposed_length
        p_hover = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exp + 0.006])
        p_push = obs.nominal_hole_pos + np.array([0.0, 0.0, z_exp - 0.010])
        for _ in range(40):
            obs, _ = env.step(ActionCommand(mode="pose", pos=p_hover, quat=q_init))
        fx_ft_list = []
        fx_jac_list = []
        for i in range(1, 61):
            a = i / 60.0
            obs, _ = env.step(ActionCommand(mode="pose", pos=(1 - a) * p_hover + a * p_push, quat=q_init))
            fx_ft_list.append(obs.wrench_ft[0])
            fx_jac_list.append(obs.wrench_jac[0])
        idx = int(np.argmax(np.abs(fx_ft_list)))
        return float(fx_ft_list[idx]), float(fx_jac_list[idx])

    fx_pos_ft, fx_pos_jac = peak_fx_during_descent(+0.0015)
    fx_neg_ft, fx_neg_jac = peak_fx_during_descent(-0.0015)

    # Hole at +X -> chamfer pushes peg toward +X (Fx > 0); hole at -X -> pushes toward -X (Fx < 0).
    assert fx_pos_ft > 0.2 and fx_pos_jac > 0.2
    assert fx_neg_ft < -0.2 and fx_neg_jac < -0.2


def test_sensor_noise_config_lpf_independent_bias_and_gaussian_noise() -> None:
    """SensorNoiseConfig LPF smooths transients and applies independent bias + noise to ft and jac."""
    # 1. Free-space independent static bias + independent Gaussian noise
    noise_cfg = SensorNoiseConfig(
        lpf_alpha=0.2,
        force_noise_std=0.25,
        torque_noise_std=0.01,
        force_bias_range=0.5,
        torque_bias_range=0.02,
    )
    env = AssemblyEnv(controller=TaskSpaceImpedanceController(), noise_cfg=noise_cfg, seed=7)
    obs = env.reset(offset=(0.0, 0.0, 0.0), seed=7)
    cmd = ActionCommand(mode="pose", pos=obs.tcp_pos.copy(), quat=obs.tcp_quat.copy())

    samples_ft = []
    samples_jac = []
    for _ in range(60):
        obs, _ = env.step(cmd)
        samples_ft.append(obs.wrench_ft.copy())
        samples_jac.append(obs.wrench_jac.copy())
    arr_ft = np.array(samples_ft)
    arr_jac = np.array(samples_jac)

    # Static bias shifts mean away from 0, and Gaussian noise gives nonzero sample std.
    assert np.linalg.norm(np.mean(arr_ft[:, :3], axis=0)) > 0.05
    assert float(np.std(arr_ft[:, 2])) > 0.05
    assert float(np.std(arr_ft[:, 4])) > 0.002
    # Independent bias and noise channels must not be identical copies.
    assert not np.allclose(arr_ft, arr_jac, atol=1e-3)
    assert np.linalg.norm(np.mean(arr_ft[:, :3], axis=0) - np.mean(arr_jac[:, :3], axis=0)) > 0.05

    # 2. LPF smoothing check: lpf_alpha=0.15 lags behind unfiltered contact force rise.
    env_raw = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        noise_cfg=SensorNoiseConfig(lpf_alpha=1.0),
    )
    env_lpf = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        noise_cfg=SensorNoiseConfig(lpf_alpha=0.15),
    )
    obs_r = env_raw.reset(offset=(0.003, 0.0, 0.0))
    obs_l = env_lpf.reset(offset=(0.003, 0.0, 0.0))
    q_init = obs_r.tcp_quat.copy()
    p_push = obs_r.nominal_hole_pos + np.array([0.0, 0.0, env_raw.workpiece.exposed_length - 0.015])

    fz_raw = []
    fz_lpf = []
    for _ in range(40):
        obs_r, _ = env_raw.step(ActionCommand(mode="pose", pos=p_push, quat=q_init))
        obs_l, _ = env_lpf.step(ActionCommand(mode="pose", pos=p_push, quat=q_init))
        fz_raw.append(obs_r.wrench_ft[2])
        fz_lpf.append(obs_l.wrench_ft[2])

    fz_raw_arr = np.array(fz_raw)
    fz_lpf_arr = np.array(fz_lpf)
    assert np.max(np.abs(np.diff(fz_lpf_arr))) < np.max(np.abs(np.diff(fz_raw_arr)))
    assert fz_lpf_arr[-1] > 2.0
