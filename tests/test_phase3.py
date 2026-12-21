"""Phase 3 verification tests: pure force-feedback blind docking baselines.

Covers:
1. ``SpiralSearchPolicy`` + ``TaskSpaceImpedanceController`` (>90% success, peak force < 15 N).
2. ``AdmittanceDockingPolicy`` + ``TaskSpaceImpedanceController`` (>90% success, peak force < 15 N,
   and significantly faster mean docking time than blind spiral search).
3. ``AdmittanceDockingPolicy`` + ``DiffIKController`` (position mode, >90% success, peak force < 15 N).
3b. ``SpiralSearchPolicy`` + ``DiffIKController`` (position mode, >90% success, peak force < 15 N).
4. ``wrench_source="jac"`` channel on clearly eccentric offset ``(+3.5 mm, -3.0 mm)``.
5. Robustness under realistic ``SensorNoiseConfig`` (LPF + Gaussian noise + static bias).
6. Strict no-vision contract & symmetric opposite-sign eccentric docking.
7. Unit tests for shared ``ArchimedeanSpiral``, quaternion rotation helpers, and
   ``AdmittanceDockingPolicy`` shallow ``INSERT`` false-trigger recovery.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from controllers import DiffIKController, TaskSpaceImpedanceController
from controllers.math_utils import quat_rotate_vec, quat_rotate_z
from envs import AssemblyEnv
from envs.base_arm_env import Observation
from policies import (
    AdmittanceDockingConfig,
    AdmittanceDockingPolicy,
    ArchimedeanSpiral,
    BasePolicy,
    SpiralSearchConfig,
    SpiralSearchPolicy,
)
from sim import SensorNoiseConfig


def _generate_offsets(
    n: int = 12, half_range_m: float = 0.005, seed: int = 42
) -> list[tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    return [
        (
            float(rng.uniform(-half_range_m, half_range_m)),
            float(rng.uniform(-half_range_m, half_range_m)),
            0.0,
        )
        for _ in range(n)
    ]


def _run_blind_episode(
    env: AssemblyEnv,
    policy: BasePolicy,
    offset: tuple[float, float, float],
    max_duration_s: float = 55.0,
    seed: int | None = None,
    wrench_source: str = "ft",
) -> dict[str, float | bool | str]:
    """Run one strictly blind docking episode passing only Observation copies to policy."""
    obs = env.reset(offset=offset, seed=seed)
    nominal_pos0 = obs.nominal_hole_pos.copy()
    policy.reset(obs)

    max_steps = max(1, int(round(max_duration_s / env.dt)))
    peak_50hz = 0.0
    info = env.get_info()
    docking_time = max_duration_s

    for _ in range(max_steps):
        # Pass a pure Observation copy so policy physically cannot access env/info state.
        blind_obs = replace(obs)
        assert np.allclose(blind_obs.nominal_hole_pos, nominal_pos0, atol=1e-12)
        cmd = policy.act(blind_obs)
        obs, info = env.step(cmd)

        assert np.all(np.isfinite(obs.q))
        assert np.all(np.isfinite(obs.wrench_ft))
        assert np.all(np.isfinite(obs.wrench_jac))

        w = obs.wrench_jac if wrench_source == "jac" else obs.wrench_ft
        peak_50hz = max(peak_50hz, float(np.linalg.norm(w[:3])))

        if info["is_inserted"] and getattr(policy, "is_seated", False):
            docking_time = float(obs.time)
            break

    return {
        "success": bool(info["is_inserted"]),
        "time_s": docking_time if info["is_inserted"] else float(obs.time),
        "depth_mm": float(info["insertion_depth"]) * 1000.0,
        "lateral_err_mm": float(info["lateral_error"]) * 1000.0,
        "peak_50hz_n": peak_50hz,
        "peak_500hz_n": float(info["episode_peak_contact_force"]),
        "state": str(getattr(policy, "state", "UNKNOWN")),
    }


@pytest.fixture(scope="module")
def shared_offsets() -> list[tuple[float, float, float]]:
    return _generate_offsets(n=12, half_range_m=0.005, seed=42)


@pytest.fixture(scope="module")
def spiral_impedance_results(shared_offsets: list[tuple[float, float, float]]) -> list[dict]:
    env = AssemblyEnv(controller=TaskSpaceImpedanceController())
    policy = SpiralSearchPolicy()
    return [_run_blind_episode(env, policy, off) for off in shared_offsets]


def test_spiral_search_impedance_success_and_peak_force(
    spiral_impedance_results: list[dict],
) -> None:
    """Test 1: SpiralSearchPolicy + TaskSpaceImpedanceController achieves >90% success and <15 N."""
    n = len(spiral_impedance_results)
    succ = [r for r in spiral_impedance_results if r["success"]]
    success_rate = len(succ) / n
    max_p50 = max(float(r["peak_50hz_n"]) for r in spiral_impedance_results)
    mean_p500 = float(np.mean([float(r["peak_500hz_n"]) for r in spiral_impedance_results]))
    max_p500 = max(float(r["peak_500hz_n"]) for r in spiral_impedance_results)

    assert success_rate > 0.90, f"Spiral+Impedance success rate too low: {len(succ)}/{n}"
    assert max_p50 < 15.0, f"Spiral+Impedance 50 Hz peak force {max_p50:.2f} N exceeded 15 N"
    assert mean_p500 < 15.0 and max_p500 < 15.0, (
        f"Spiral+Impedance 500 Hz peak force too high: mean={mean_p500:.2f} N, max={max_p500:.2f} N"
    )


def test_admittance_docking_impedance_faster_than_spiral(
    shared_offsets: list[tuple[float, float, float]],
    spiral_impedance_results: list[dict],
) -> None:
    """Test 2: AdmittanceDockingPolicy + TaskSpaceImpedanceController >90% success, <15 N, faster than Spiral."""
    env = AssemblyEnv(controller=TaskSpaceImpedanceController())
    policy = AdmittanceDockingPolicy()
    results = [_run_blind_episode(env, policy, off) for off in shared_offsets]

    n = len(results)
    succ = [r for r in results if r["success"]]
    success_rate = len(succ) / n
    max_p50 = max(float(r["peak_50hz_n"]) for r in results)
    max_p500 = max(float(r["peak_500hz_n"]) for r in results)

    assert success_rate > 0.90, f"Admittance+Impedance success rate too low: {len(succ)}/{n}"
    assert max_p50 < 15.0, f"Admittance+Impedance 50 Hz peak force {max_p50:.2f} N exceeded 15 N"
    assert max_p500 < 15.0, f"Admittance+Impedance 500 Hz peak force {max_p500:.2f} N exceeded 15 N"

    spiral_mean_t = float(
        np.mean([float(r["time_s"]) for r in spiral_impedance_results if r["success"]])
    )
    admit_mean_t = float(np.mean([float(r["time_s"]) for r in succ]))
    assert admit_mean_t < 0.85 * spiral_mean_t, (
        f"Expected Admittance ({admit_mean_t:.2f} s) to be significantly faster than "
        f"blind Spiral ({spiral_mean_t:.2f} s) on Impedance."
    )


def test_admittance_docking_diff_ik_position_mode(
    shared_offsets: list[tuple[float, float, float]],
) -> None:
    """Test 3: AdmittanceDockingPolicy + DiffIKController (position mode) achieves >90% success and <15 N."""
    env = AssemblyEnv(controller=DiffIKController())
    assert env.scene_cfg.actuation_mode == "position"
    policy = AdmittanceDockingPolicy()
    results = [_run_blind_episode(env, policy, off) for off in shared_offsets]

    n = len(results)
    succ = [r for r in results if r["success"]]
    success_rate = len(succ) / n
    max_p50 = max(float(r["peak_50hz_n"]) for r in results)
    max_p500 = max(float(r["peak_500hz_n"]) for r in results)

    assert success_rate > 0.90, f"Admittance+DiffIK success rate too low: {len(succ)}/{n}"
    assert max_p50 < 15.0, f"Admittance+DiffIK 50 Hz peak force {max_p50:.2f} N exceeded 15 N"
    assert max_p500 < 15.0, f"Admittance+DiffIK 500 Hz peak force {max_p500:.2f} N exceeded 15 N"


def test_spiral_search_diff_ik_position_mode(
    shared_offsets: list[tuple[float, float, float]],
) -> None:
    """Test 3b: SpiralSearchPolicy + DiffIKController (position mode) achieves >90% success and <15 N."""
    env = AssemblyEnv(controller=DiffIKController())
    assert env.scene_cfg.actuation_mode == "position"
    policy = SpiralSearchPolicy()
    results = [_run_blind_episode(env, policy, off) for off in shared_offsets]

    n = len(results)
    succ = [r for r in results if r["success"]]
    success_rate = len(succ) / n
    max_p50 = max(float(r["peak_50hz_n"]) for r in results)
    max_p500 = max(float(r["peak_500hz_n"]) for r in results)

    assert success_rate > 0.90, f"Spiral+DiffIK success rate too low: {len(succ)}/{n}"
    assert max_p50 < 15.0, f"Spiral+DiffIK 50 Hz peak force {max_p50:.2f} N exceeded 15 N"
    assert max_p500 < 15.0, f"Spiral+DiffIK 500 Hz peak force {max_p500:.2f} N exceeded 15 N"


@pytest.mark.parametrize(
    "policy_cls,cfg_cls,ctrl_cls",
    [
        (SpiralSearchPolicy, SpiralSearchConfig, TaskSpaceImpedanceController),
        (AdmittanceDockingPolicy, AdmittanceDockingConfig, TaskSpaceImpedanceController),
        (AdmittanceDockingPolicy, AdmittanceDockingConfig, DiffIKController),
    ],
)
def test_jacobian_wrench_source_eccentric_docking(policy_cls, cfg_cls, ctrl_cls) -> None:
    """Test 4: wrench_source='jac' (non-ideal F/T) docks cleanly at (+3.5 mm, -3.0 mm)."""
    env = AssemblyEnv(controller=ctrl_cls())
    policy = policy_cls(cfg_cls(wrench_source="jac"))
    res = _run_blind_episode(env, policy, offset=(0.0035, -0.0030, 0.0), wrench_source="jac")

    assert res["success"], f"{policy_cls.__name__}+{ctrl_cls.__name__} (jac) failed: {res}"
    assert float(res["peak_500hz_n"]) < 15.0, (
        f"{policy_cls.__name__}+{ctrl_cls.__name__} (jac) peak500={res['peak_500hz_n']:.2f} N >= 15 N"
    )


@pytest.mark.parametrize(
    "policy_cls",
    [SpiralSearchPolicy, AdmittanceDockingPolicy],
)
def test_sensor_noise_robustness_both_policies(policy_cls) -> None:
    """Test 5: Both policies complete eccentric docking robustly under SensorNoiseConfig."""
    noise_cfg = SensorNoiseConfig(
        lpf_alpha=0.3,
        force_noise_std=0.15,
        torque_noise_std=0.002,
        force_bias_range=0.2,
    )
    env = AssemblyEnv(
        controller=TaskSpaceImpedanceController(),
        noise_cfg=noise_cfg,
        seed=123,
    )
    policy = policy_cls()
    res = _run_blind_episode(env, policy, offset=(0.0030, -0.0025, 0.0), seed=123)

    assert res["success"], f"{policy_cls.__name__} failed under SensorNoiseConfig: {res}"
    assert float(res["peak_500hz_n"]) < 15.0, (
        f"{policy_cls.__name__} noisy peak500={res['peak_500hz_n']:.2f} N >= 15 N"
    )


@pytest.mark.parametrize(
    "policy_cls",
    [SpiralSearchPolicy, AdmittanceDockingPolicy],
)
def test_strict_no_vision_and_symmetric_eccentric_docking(policy_cls) -> None:
    """Test 6: Strict no-vision contract — identical nominal_hole_pos yet succeeds on opposite-sign offsets."""
    env = AssemblyEnv(controller=TaskSpaceImpedanceController())
    policy = policy_cls()

    off_pos = (0.0032, -0.0022, 0.0)
    off_neg = (-0.0032, 0.0022, 0.0)

    obs_pos0 = env.reset(offset=off_pos)
    obs_neg0 = env.reset(offset=off_neg)
    assert isinstance(obs_pos0, Observation)
    assert obs_pos0.nominal_hole_pos is not None and obs_neg0.nominal_hole_pos is not None
    # Observation reveals zero information about the true socket offset.
    assert np.allclose(obs_pos0.nominal_hole_pos, obs_neg0.nominal_hole_pos, atol=1e-12)
    assert np.allclose(obs_pos0.nominal_hole_quat, obs_neg0.nominal_hole_quat, atol=1e-12)

    res_pos = _run_blind_episode(env, policy, offset=off_pos)
    res_neg = _run_blind_episode(env, policy, offset=off_neg)

    assert res_pos["success"], f"{policy_cls.__name__} failed on {off_pos}: {res_pos}"
    assert res_neg["success"], f"{policy_cls.__name__} failed on {off_neg}: {res_neg}"
    assert float(res_pos["peak_500hz_n"]) < 15.0
    assert float(res_neg["peak_500hz_n"]) < 15.0


def test_archimedean_spiral_and_math_helpers() -> None:
    """Unit test for shared ArchimedeanSpiral geometry, constant arc speed, reversal, and set_pitch."""
    center = np.array([0.485, 0.010], dtype=np.float64)
    spiral = ArchimedeanSpiral(pitch=0.002, speed=0.004, max_radius=0.006, center_xy=center)
    assert np.allclose(spiral.position(), center)

    dt = 0.02
    prev = spiral.position()
    hit_max = False
    for _ in range(800):
        curr = spiral.step(dt)
        step_len = float(np.linalg.norm(curr - prev))
        assert step_len <= 0.004 * dt * 1.15 + 1e-9
        assert spiral.radius <= 0.006 + 1e-9
        if spiral.direction < 0.0:
            hit_max = True
            break
        prev = curr
    assert hit_max, "Spiral should reverse direction upon reaching max_radius."

    # Radius-preserving pitch switch keeps current radius strictly continuous.
    r_before = spiral.radius
    spiral.set_pitch(0.0012)
    assert abs(spiral.radius - r_before) < 1e-12
    assert spiral.pitch == pytest.approx(0.0012)

    # Verify quat_rotate_z matches quat_rotate_vec([0, 0, L]).
    q_test = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)  # 180 deg about Y
    v_z = quat_rotate_z(q_test, 0.035)
    v_gen = quat_rotate_vec(q_test, np.array([0.0, 0.0, 0.035]))
    assert np.allclose(v_z, [0.0, 0.0, -0.035], atol=1e-12)
    assert np.allclose(v_z, v_gen, atol=1e-12)


def test_admittance_insert_false_trigger_recovery() -> None:
    """Verify AdmittanceDockingPolicy retreats from shallow stalled INSERT back to ADMITTANCE_ALIGN."""
    cfg = AdmittanceDockingConfig(insert_false_trigger_timeout=0.4)
    policy = AdmittanceDockingPolicy(cfg)

    nominal = np.array([0.485, 0.0, 0.0605], dtype=np.float64)
    q_down = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    tcp_shallow = nominal + np.array([0.0, 0.0, cfg.peg_exposed_length - 0.0003], dtype=np.float64)
    obs0 = Observation(
        q=np.zeros(7),
        dq=np.zeros(7),
        tau_measured=np.zeros(7),
        tcp_pos=tcp_shallow.copy(),
        tcp_quat=q_down.copy(),
        tcp_vel=np.zeros(6),
        wrench_ft=np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
        wrench_jac=np.zeros(6),
        nominal_hole_pos=nominal.copy(),
        nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        time=0.0,
    )
    policy.reset(obs0)
    # Simulate premature entry into INSERT while tip stays stuck at 0.3 mm depth under 2.5 N.
    policy._state = "INSERT"
    policy._pos_ref = tcp_shallow.copy()
    policy._on_enter_insert(obs0, tip_z=float(nominal[2] - 0.0003), mouth_z=float(nominal[2]))

    for k in range(1, 35):
        obs_k = replace(obs0, time=k * 0.02)
        policy.act(obs_k)
        if policy.state == "ADMITTANCE_ALIGN":
            break

    assert policy.state == "ADMITTANCE_ALIGN", (
        f"Expected false-trigger INSERT stall to retreat to ADMITTANCE_ALIGN, stayed in {policy.state}"
    )
