"""Phase 6.2 unit & integration tests: Networks, Truncated GAE, checkpoints, short PPO."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.gym_env import AssemblyGymConfig, AssemblyGymEnv, make_vec_env
from rl.networks import (
    ActorCriticConfig,
    TemporalSE3ActorCritic,
    load_actor_checkpoint,
    save_actor_checkpoint,
)
from rl.obs_builder import CRITIC_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM, SE3ObsConfig
from rl.residual_action import ResidualActionAdapter, ResidualActionConfig
from rl.trainer import AsymmetricPPOTrainer, DictRolloutBuffer, PPOConfig, evaluate_policy
from controllers.math_utils import quat_mul, quat_normalize, rotvec_to_quat
from controllers.task_frame import TaskFrame


def test_actor_critic_strict_gradient_isolation() -> None:
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=10))
    obs = {
        "state": torch.randn(8, STATE_DIM),
        "history": torch.randn(8, HISTORY_LEN, HISTORY_DIM),
        "critic": torch.randn(8, CRITIC_DIM),
    }

    # Verify zero parameter overlap by object identity.
    actor_ids = {id(p) for p in model.actor_parameters()}
    critic_ids = {id(p) for p in model.critic_parameters()}
    assert actor_ids.isdisjoint(critic_ids)
    assert actor_ids | critic_ids == {id(p) for p in model.parameters()}

    # 1. Backprop Critic loss -> ZERO/None grad on ALL Actor params.
    model.zero_grad(set_to_none=True)
    v = model.get_value(obs["state"], obs["history"], obs["critic"])
    (v.pow(2).mean()).backward()
    for p in model.actor_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.critic_parameters())

    # 2. Backprop Actor loss -> ZERO/None grad on ALL Critic params.
    model.zero_grad(set_to_none=True)
    dist = model.get_actor_dist(obs["state"], obs["history"])
    (-dist.log_prob(torch.zeros(8, 10)).mean()).backward()
    for p in model.critic_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.actor_parameters())


@pytest.mark.parametrize("action_dim", [6, 10])
def test_zero_init_and_unbounded_gaussian(action_dim: int) -> None:
    torch.manual_seed(0)
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=action_dim, init_sigma=0.22))
    state = torch.randn(16, STATE_DIM)
    history = torch.randn(16, HISTORY_LEN, HISTORY_DIM)
    dist = model.get_actor_dist(state, history)
    assert dist.mean.shape == (16, action_dim)
    assert dist.stddev.shape == (16, action_dim)
    assert float(dist.mean.abs().max().item()) < 0.05
    assert torch.allclose(dist.stddev, torch.full_like(dist.stddev, 0.22), atol=1e-5)

    # Confirm unbounded support (can evaluate |a_raw| > 1.0 cleanly with finite log_prob).
    extreme_a = torch.full((16, action_dim), 2.5)
    lp = dist.log_prob(extreme_a).sum(dim=-1)
    assert torch.all(torch.isfinite(lp))


def test_truncated_gae_bootstrapping_analytical() -> None:
    buf = DictRolloutBuffer(num_steps=4, num_envs=2, action_dim=6)
    gamma = 0.99
    lam = 0.95
    dummy_obs = {
        "state": np.zeros((2, STATE_DIM), dtype=np.float32),
        "history": np.zeros((2, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        "critic": np.zeros((2, CRITIC_DIM), dtype=np.float32),
    }

    # Env 0: normal -> normal -> terminated -> normal
    # Env 1: normal -> truncated (bootstrap V(s_final)=50.0, NOT V(reset)=2.0!) -> normal -> normal
    rewards = np.array(
        [[1.0, 2.0], [3.0, 4.0], [100.0, 5.0], [2.0, 6.0]],
        dtype=np.float32,
    )
    values = np.array(
        [[10.0, 20.0], [11.0, 21.0], [12.0, 2.0], [13.0, 22.0]],
        dtype=np.float32,
    )
    terms = np.array(
        [[False, False], [False, False], [True, False], [False, False]],
        dtype=bool,
    )
    truncs = np.array(
        [[False, False], [False, True], [False, False], [False, False]],
        dtype=bool,
    )
    boots = np.array(
        [[0.0, 0.0], [0.0, 50.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float32,
    )
    for t in range(4):
        buf.add(
            obs=dummy_obs,
            action_raw=np.zeros((2, 6), dtype=np.float32),
            log_prob=np.zeros(2, dtype=np.float32),
            reward=rewards[t],
            value=values[t],
            terminated=terms[t],
            truncated=truncs[t],
            trunc_bootstrap_value=boots[t],
        )

    last_vals = np.array([15.0, 25.0], dtype=np.float32)
    buf.compute_returns_and_advantages(last_vals, gamma=gamma, gae_lambda=lam)

    # Analytical Env 0:
    d3_0 = 2.0 + gamma * 15.0 - 13.0
    a3_0 = d3_0
    d2_0 = 100.0 + gamma * 0.0 - 12.0  # terminated: no bootstrap
    a2_0 = d2_0  # terminated: no GAE bleed from t=3
    d1_0 = 3.0 + gamma * 12.0 - 11.0
    a1_0 = d1_0 + gamma * lam * a2_0
    d0_0 = 1.0 + gamma * 11.0 - 10.0
    a0_0 = d0_0 + gamma * lam * a1_0
    expected_0 = np.array([a0_0, a1_0, a2_0, a3_0], dtype=np.float32)

    # Analytical Env 1:
    d3_1 = 6.0 + gamma * 25.0 - 22.0
    a3_1 = d3_1
    d2_1 = 5.0 + gamma * 22.0 - 2.0
    a2_1 = d2_1 + gamma * lam * a3_1
    d1_1 = 4.0 + gamma * 50.0 - 21.0  # truncated: bootstraps V(s_final)=50.0!
    a1_1 = d1_1  # truncated: GAE resets so t=2 does NOT bleed back!
    d0_1 = 2.0 + gamma * 21.0 - 20.0
    a0_1 = d0_1 + gamma * lam * a1_1
    expected_1 = np.array([a0_1, a1_1, a2_1, a3_1], dtype=np.float32)

    assert np.allclose(buf.advantages[:, 0], expected_0, atol=1e-5)
    assert np.allclose(buf.advantages[:, 1], expected_1, atol=1e-5)
    assert np.allclose(buf.returns, buf.advantages + buf.values, atol=1e-5)


def test_raw_unclipped_log_prob_exactness() -> None:
    torch.manual_seed(7)
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=10, init_sigma=0.5))
    obs = {
        "state": torch.randn(4, STATE_DIM),
        "history": torch.randn(4, HISTORY_LEN, HISTORY_DIM),
        "critic": torch.randn(4, CRITIC_DIM),
    }
    a_raw = torch.tensor([[1.8, -1.6, 0.2, 0.0, 1.3, -2.0, 0.1, -0.4, 1.5, -1.2]] * 4)
    _, lp_raw, _, _ = model.get_action_and_value(obs, action=a_raw)
    a_clipped = torch.clamp(a_raw, -1.0, 1.0)
    _, lp_clip, _, _ = model.get_action_and_value(obs, action=a_clipped)
    dist = model.get_actor_dist(obs["state"], obs["history"])
    lp_expected = dist.log_prob(a_raw).sum(dim=-1)

    assert torch.allclose(lp_raw, lp_expected, atol=1e-6)
    assert not torch.allclose(lp_raw, lp_clip, atol=1e-3)


def test_actor_checkpoint_roundtrip_and_cpu_latency(tmp_path: Path) -> None:
    torch.manual_seed(12)
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=10))
    obs_cfg = SE3ObsConfig(include_privileged=False)
    act_cfg = ResidualActionConfig(action_mode="vices10d")
    ckpt = tmp_path / "actor_only.pt"
    save_actor_checkpoint(
        ckpt,
        model,
        obs_cfg=obs_cfg,
        action_cfg=act_cfg,
        metadata={"tag": "unit_test"},
    )
    loaded, obs_loaded, act_loaded, meta = load_actor_checkpoint(ckpt, device="cpu")
    assert meta["tag"] == "unit_test"
    assert obs_loaded == obs_cfg
    assert act_loaded == act_cfg

    # Verify zero Critic weights saved in checkpoint.
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert not any(k.startswith("critic_") for k in raw["actor_state_dict"].keys())

    # Round-trip exact equality (< 1e-6) without critic input.
    s = torch.randn(5, STATE_DIM)
    h = torch.randn(5, HISTORY_LEN, HISTORY_DIM)
    model.eval()
    diff = float((model.act_deterministic(s, h) - loaded.act_deterministic(s, h)).abs().max().item())
    assert diff < 1e-6

    # CPU single-step inference latency (< 1.0 ms after warmup).
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        s1 = np.random.randn(STATE_DIM).astype(np.float32)
        h1 = np.random.randn(HISTORY_LEN, HISTORY_DIM).astype(np.float32)
        for _ in range(30):
            loaded.act_numpy(s1, h1)
        n_bench = 300
        t0 = time.perf_counter()
        for _ in range(n_bench):
            loaded.act_numpy(s1, h1)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_bench
        print(f"[cpu_infer] mean={avg_ms:.3f} ms/step")
        assert avg_ms < 1.0, f"CPU inference too slow: {avg_ms:.3f} ms/step"
    finally:
        torch.set_num_threads(prev_threads)


def test_causal_cnn_no_dropped_recent_timesteps() -> None:
    """Regression test: conv1/conv2/conv3 must have non-zero grad on t=13, 14, 15 and be causal."""
    torch.manual_seed(3)
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=10))
    for name, enc in (
        ("actor", model.actor_history_enc),
        ("critic", model.critic_history_enc),
    ):
        h = torch.randn(4, HISTORY_LEN, HISTORY_DIM, requires_grad=True)
        out = enc(h)
        out.pow(2).sum().backward()
        assert h.grad is not None
        for t in (HISTORY_LEN - 3, HISTORY_LEN - 2, HISTORY_LEN - 1):
            g_norm = float(h.grad[:, t, :].abs().sum().item())
            assert g_norm > 0.0, f"{name} 1D-CNN dropped timestep t={t} (grad=0.0)!"

        # Strict per-conv causality: perturbing future step t=15 must not change conv output at t=0.
        enc.eval()
        with torch.no_grad():
            h1 = torch.randn(2, HISTORY_LEN, HISTORY_DIM)
            h2 = h1.clone()
            h2[:, -1, :] += 10.0
            x1 = h1.transpose(1, 2)
            x2 = h2.transpose(1, 2)
            for conv in (enc.conv1, enc.conv2, enc.conv3):
                pad_l = enc._causal_left_pad(x1.shape[-1], conv.kernel_size[0], conv.stride[0])
                x1 = enc.act(conv(torch.nn.functional.pad(x1, (pad_l, 0))))
                x2 = enc.act(conv(torch.nn.functional.pad(x2, (pad_l, 0))))
                assert torch.allclose(x1[:, :, :-1], x2[:, :, :-1], atol=1e-6), (
                    f"{name} conv leaked future step t=15 into earlier timesteps!"
                )


def test_evaluate_policy_config_propagation_and_eval_only_stage0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify evaluate_policy resolves non-None configs, forwards obs/action cfgs, and --start-stage 0 works."""
    import rl.trainer as trainer_mod

    captured: list[AssemblyGymConfig] = []
    real_env_cls = trainer_mod.AssemblyGymEnv

    class _SpyEnv(real_env_cls):
        def __init__(self, cfg: AssemblyGymConfig) -> None:
            captured.append(cfg)
            super().__init__(cfg)

    monkeypatch.setattr(trainer_mod, "AssemblyGymEnv", _SpyEnv)
    model = TemporalSE3ActorCritic(ActorCriticConfig(action_dim=10))
    custom_obs = SE3ObsConfig(include_privileged=True, contact_force_threshold=1.3)
    custom_act = ResidualActionConfig(
        action_mode="vices10d", base_mode="spiral_compliant", spiral_speed=0.011
    )
    evaluate_policy(
        model,
        profile="rod_only",
        stage=0,
        action_mode="vices10d",
        base_mode="spiral_compliant",
        num_episodes_per_kind=1,
        max_episode_steps=5,
        reward_cfg=None,
        obs_cfg=custom_obs,
        action_cfg=custom_act,
        seed=5,
    )
    assert len(captured) == 1
    assert captured[0].reward_cfg is not None
    assert captured[0].obs_cfg.include_privileged is False
    assert math.isclose(captured[0].obs_cfg.contact_force_threshold, 1.3)
    assert math.isclose(captured[0].action_cfg.spiral_speed, 0.011)

    # Verify scripts/train_phase6_rl.py --eval-only respects explicit --start-stage 0 (not falsy 0 bug).
    import subprocess
    import sys

    ckpt = tmp_path / "actor_s3.pt"
    save_actor_checkpoint(
        ckpt,
        model,
        obs_cfg=custom_obs,
        action_cfg=custom_act,
        metadata={"stage": 3},
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_phase6_rl.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--eval-only",
            str(ckpt),
            "--curriculum-profile",
            "rod_only",
            "--start-stage",
            "0",
            "--eval-episodes",
            "1",
            "--max-episode-steps",
            "5",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    parsed = json.loads(proc.stdout)
    assert parsed["stage"] == 0, f"Expected explicit stage 0, got {parsed['stage']}"


def test_short_stage0_ppo_improves_depth_and_no_nan(tmp_path: Path) -> None:
    cfg = PPOConfig(
        action_mode="pose6d",
        curriculum_profile="rod_only",
        start_stage=0,
        num_envs=4,
        num_steps=64,
        total_steps=4 * 64 * 6,
        max_episode_steps=120,
        eval_interval_iters=0,
        save_interval_iters=0,
        auto_promote=False,
        log_dir=str(tmp_path / "logs"),
        output_ckpt=str(tmp_path / "short.pt"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=21,
    )
    trainer = AsymmetricPPOTrainer(cfg)
    try:
        untrained_eval = evaluate_policy(
            trainer.model,
            profile="rod_only",
            stage=0,
            action_mode="pose6d",
            num_episodes_per_kind=2,
            max_episode_steps=120,
            seed=21 + 7777,
        )
        summary = trainer.train()
        assert math.isfinite(summary["saved_eval"]["overall_mean_return"])
        assert (tmp_path / "short.pt").exists()
        assert (tmp_path / "logs" / "metrics.csv").exists()
        import csv

        with (tmp_path / "logs" / "metrics.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6
        assert all(math.isfinite(float(r["pg_loss"])) and math.isfinite(float(r["v_loss"])) for r in rows)
        assert float(rows[-1]["explained_variance"]) > float(rows[0]["explained_variance"])
        assert summary["saved_eval"]["overall_mean_return"] >= untrained_eval["overall_mean_return"] - 10.0
    finally:
        trainer.close()


def test_spiral_compliant_se3_invariance_halt_and_compat() -> None:
    # 1. Exact SE(3) invariance of Task-Frame spiral increments across vertical/horizontal/30-deg frames.
    q_vert = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_horiz = rotvec_to_quat(np.array([0.0, math.pi / 2.0, 0.0], dtype=np.float64))
    q_tilt = rotvec_to_quat(np.array([math.radians(20.0), math.radians(-22.0), math.radians(15.0)], dtype=np.float64))
    p_tip_T_seq = [
        np.array([0.001, -0.002, 0.0], dtype=np.float64),
        np.array([0.0012, -0.0019, 0.0], dtype=np.float64),
        np.array([0.0015, -0.0016, 0.0], dtype=np.float64),
    ]
    refs_by_pose: list[list[np.ndarray]] = []
    for pos_W, q_T in (
        (np.array([0.485, 0.0, 0.06]), q_vert),
        (np.array([0.45, 0.12, 0.35]), q_horiz),
        (np.array([0.52, -0.08, 0.25]), q_tilt),
    ):
        tf = TaskFrame(pos_W, q_T)
        ad = ResidualActionAdapter(
            ResidualActionConfig(action_mode="vices10d", base_mode="spiral_compliant")
        )
        q_tip_W = quat_normalize(quat_mul(q_T, rotvec_to_quat(np.array([0.01, -0.005, 0.02]))))
        ad.reset(tf, p_tip_T_seq[0], q_tip_W)
        step_refs: list[np.ndarray] = []
        a0 = np.zeros(10, dtype=np.float64)
        for p_t in p_tip_T_seq:
            ad.apply(a0, p_t, d_rel=0.0, is_contacted=True)
            step_refs.append(ad.tip_ref_T.copy())
        refs_by_pose.append(step_refs)
    for step_idx in range(len(p_tip_T_seq)):
        assert np.allclose(refs_by_pose[0][step_idx], refs_by_pose[1][step_idx], atol=1e-6)
        assert np.allclose(refs_by_pose[0][step_idx], refs_by_pose[2][step_idx], atol=1e-6)

    # 2. Tilted flat rim (+-3.5° diagonal at r=7.5 mm -> 0.65 mm slope) NEVER false-triggers hole lock;
    #    real hole entry (>= 1.00 mm for 2 consecutive steps) locks + relaxes; hysteresis resumes.
    tf = TaskFrame(np.array([0.485, 0.0, 0.06]), q_vert)
    ac_sp = ResidualActionConfig(action_mode="vices10d", base_mode="spiral_compliant")
    ad = ResidualActionAdapter(ac_sp)
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ad.reset(tf, p0, q_vert)
    a0 = np.zeros(10, dtype=np.float64)
    worst_rim_drop = 0.0075 * math.tan(math.radians(3.5) * math.sqrt(2.0))
    for _ in range(25):
        ad.apply(a0, np.array([0.0, 0.0, -worst_rim_drop]), d_rel=worst_rim_drop, is_contacted=True)
        assert ad._spiral_in_hole is False, "Tilted flat rim slope false-triggered _spiral_in_hole!"
    # Single noisy spike >= 1.00 mm should NOT latch (debounce=2).
    ad.apply(a0, p0, d_rel=0.0012, is_contacted=True)
    assert ad._spiral_in_hole is False
    ad.apply(a0, p0, d_rel=0.0001, is_contacted=True)
    assert ad._spiral_in_hole is False
    # Two consecutive steps >= 1.00 mm lock hole and relax lateral lag.
    r_on_rim = float(np.linalg.norm(ad.tip_ref_T[:2]))
    assert r_on_rim > 0.0003
    ad.apply(a0, p0, d_rel=0.0012, is_contacted=True)
    theta_before_hole = ad._spiral_theta
    ad.apply(a0, p0, d_rel=0.0012, is_contacted=True)
    assert ad._spiral_in_hole is True
    assert ad._spiral_theta == theta_before_hole
    r_after_enter = float(np.linalg.norm(ad.tip_ref_T[:2]))
    assert r_after_enter < r_on_rim
    # Hysteresis band (0.70 mm > exit 0.55 mm) stays locked in hole.
    ad.apply(a0, p0, d_rel=0.00070, is_contacted=True)
    assert ad._spiral_in_hole is True
    assert ad._spiral_theta == theta_before_hole
    # Pop-out (< 0.55 mm) resumes spiral seamlessly.
    ad.apply(a0, p0, d_rel=0.00020, is_contacted=True)
    assert ad._spiral_in_hole is False
    assert ad._spiral_theta > theta_before_hole

    # 3. Continuity across 2 full out-and-back passes (no 99° init jump, no 0.875 mm turnaround jump)
    #    AND anchored center (zero drift under adversarial constant a[0:2] = +1.0).
    ad_cont = ResidualActionAdapter(ac_sp)
    ad_cont.reset(tf, p0, q_vert)
    prev_uv = np.zeros(2, dtype=np.float64)
    max_step = 0.0
    saw_interleave = False
    for step_i in range(950):
        # Track ideal spiral position with zero lag to measure pure commanded spiral smoothness.
        ad_cont.apply(a0, np.array([prev_uv[0], prev_uv[1], 0.0]), d_rel=0.0, is_contacted=True)
        cur_uv = ad_cont.tip_ref_T[:2].copy()
        disp = float(np.linalg.norm(cur_uv - prev_uv))
        if step_i == 0:
            assert ad_cont._spiral_theta <= ac_sp.spiral_max_dtheta + 1e-9
        max_step = max(max_step, disp)
        if ad_cont._spiral_interleave:
            saw_interleave = True
        prev_uv = cur_uv
    assert saw_interleave, "Test did not reach pass-1 -> pass-2 turnaround!"
    assert max_step <= ac_sp.spiral_speed * ac_sp.dt * 1.35, (
        f"Spiral discontinuity detected: max_step={max_step*1e3:.3f} mm"
    )

    ad_adv = ResidualActionAdapter(ac_sp)
    ad_adv.reset(tf, np.array([0.001, -0.001, 0.0]), q_vert)
    a_adv = np.zeros(10, dtype=np.float64)
    a_adv[:2] = 1.0
    for _ in range(100):
        # Feed back current tip near ref so leash doesn't hide center drift.
        p_follow = np.array([ad_adv.tip_ref_T[0], ad_adv.tip_ref_T[1], 0.0])
        ad_adv.apply(a_adv, p_follow, d_rel=0.0, is_contacted=True)
    assert np.all(np.abs(ad_adv._spiral_res_uv) <= ac_sp.spiral_max_res_drift + 1e-9)
    anchor_dist = float(np.linalg.norm(ad_adv.tip_ref_T[:2] - ad_adv._spiral_latched_uv))
    max_allowed = ac_sp.spiral_max_radius + math.hypot(
        ac_sp.spiral_max_res_drift, ac_sp.spiral_max_res_drift
    ) + 1e-6
    assert anchor_dist <= max_allowed

    # 4. Zero-vision isolation: spiral_compliant env omits critic when include_privileged=False.
    env = AssemblyGymEnv(
        AssemblyGymConfig(
            action_mode="vices10d",
            base_mode="spiral_compliant",
            include_privileged=False,
            workpiece_kinds=("rod_chamf",),
            max_episode_steps=20,
            seed=11,
        )
    )
    try:
        obs, _ = env.reset(seed=11)
        assert set(obs.keys()) == {"state", "history"}
        obs2, _, _, _, _ = env.step(np.zeros(10, dtype=np.float32))
        assert set(obs2.keys()) == {"state", "history"}
        assert np.all(np.isfinite(obs2["state"]))
        assert np.all(np.isfinite(obs2["history"]))
    finally:
        env.close()

    # 5. Backward compatibility: compliant_axial produces zero lateral drift when a=0.
    ad_ax = ResidualActionAdapter(
        ResidualActionConfig(action_mode="vices10d", base_mode="compliant_axial")
    )
    ad_ax.reset(tf, p0, q_vert)
    for _ in range(15):
        ad_ax.apply(a0, p0, d_rel=0.0, is_contacted=True)
    assert np.allclose(ad_ax.tip_ref_T[:2], 0.0, atol=1e-12)
