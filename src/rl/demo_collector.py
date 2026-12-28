"""Optional Task-Frame BC warm-start helper (non-blocking ablation per Locked Q1).

Implements a strictly no-vision, SE(3)-invariant stateless Task-Frame spiral +
active-compliance teacher operating on ``(p_tip^T, w_tip^T, d_rel, is_contacted,
symmetry)``, collects demonstrations inside :class:`AssemblyGymEnv`, clones the
Actor mean via supervised MSE (optionally augmenting with mild noise), and
freezes the Actor for Critic warm-up prior to Asymmetric PPO fine-tuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from rl.domain_rand import CurriculumProfile, WorkpieceKind, build_curriculum_stages
from rl.gym_env import AssemblyGymConfig, AssemblyGymEnv
from rl.networks import TemporalSE3ActorCritic
from rl.residual_action import ActionMode, BaseMode, ResidualActionConfig
from rl.trainer import AsymmetricPPOTrainer


@dataclass
class BCDataset:
    """Actor-only behavior cloning dataset."""

    states: np.ndarray  # (N, 44)
    histories: np.ndarray  # (N, 16, 12)
    actions: np.ndarray  # (N, action_dim)


def spiral_teacher_action(
    state: np.ndarray,
    *,
    action_mode: ActionMode = "vices10d",
    spiral_pitch: float = 0.0018,
    spiral_speed: float = 0.012,
    max_radius: float = 0.0072,
    delta_uv: float = 0.00055,
    dt: float = 0.02,
    target_rim_force: float = 1.8,
) -> np.ndarray:
    """Stateless, strictly no-vision SE(3)-invariant spiral + compliance teacher.

    Uses ONLY normalized Actor ``state (44,)`` — zero ground truth, zero vision.
    Steers ``p_ref = p_tip + e_ref`` along an Archimedean spiral with spring-lag
    pausing and immediately switches to compliant centering once ``d_rel >= 0.40 mm``.
    """
    u = float(state[0]) * 0.015
    v = float(state[1]) * 0.015
    d_rel = float(state[3]) * 0.025
    is_contacted = float(state[4]) > 0.5
    fu = float(state[14]) * 15.0
    fv = float(state[15]) * 15.0
    fn = float(state[16]) * 15.0
    tu = float(state[17]) * 0.25
    tv = float(state[18]) * 0.25
    tau_ax = float(state[20]) * 0.15
    eu_ref = float(state[21]) * 0.004
    ev_ref = float(state[22]) * 0.004
    is_non_circ = float(state[43]) > 0.5

    u_ref = u + eu_ref
    v_ref = v + ev_ref
    lag_uv = math.hypot(eu_ref, ev_ref)

    action_dim = 6 if action_mode == "pose6d" else 10
    a = np.zeros(action_dim, dtype=np.float32)

    if d_rel >= 0.00040:
        # Chamfer/bore insertion phase: stop spiraling, recenter p_ref onto tip + yield to contact.
        du_cmd = -0.35 * eu_ref + float(np.clip(fu * 0.00009, -0.00032, 0.00032))
        dv_cmd = -0.35 * ev_ref + float(np.clip(fv * 0.00009, -0.00032, 0.00032))
        a[0] = float(np.clip(du_cmd / delta_uv, -0.80, 0.80))
        a[1] = float(np.clip(dv_cmd / delta_uv, -0.80, 0.80))
        if d_rel < 0.0020:
            a[2] = float(np.clip((fn - 3.0) * 0.45, -0.85, 0.45))
        else:
            a[2] = float(np.clip(-0.92 + max(0.0, fn - 6.0) * 0.25, -0.92, 0.45))
        a[3] = float(np.clip(tu * 5.5, -0.8, 0.8))
        a[4] = float(np.clip(tv * 5.5, -0.8, 0.8))
        if is_non_circ:
            a[5] = float(np.clip(tau_ax * 9.0, -0.8, 0.8))
        if action_mode == "vices10d":
            a[6] = -0.75  # soft lateral k_uv ~ 190 N/m so chamfer guides peg inward
            a[7] = 0.90 if d_rel >= 0.0020 else -0.50
            a[8] = -0.80  # soft tilt compliance for 0.1 mm tight holes
            a[9] = -0.75 if is_non_circ else 0.0
    elif is_contacted or fn > 0.6:
        # Advance p_ref along exact Archimedean spiral in Task Frame; throttle lead if lagging.
        speed_scale = float(np.clip(1.0 - max(0.0, lag_uv - 0.0010) / 0.0014, 0.0, 1.0))
        r = math.hypot(u_ref, v_ref)
        b = spiral_pitch / (2.0 * math.pi)
        theta = r / max(b, 1e-6)
        ds = math.hypot(r, b)
        dtheta = (spiral_speed * speed_scale * dt) / max(ds, 1e-6)
        if r >= max_radius:
            theta_next = max(0.0, theta - dtheta)
            ang = math.atan2(v_ref, u_ref) if r >= 1e-5 else 0.0
            ang_next = ang - dtheta
        else:
            theta_next = theta + dtheta
            ang = math.atan2(v_ref, u_ref) if r >= 1e-5 else 0.0
            ang_next = ang + dtheta
        r_next = b * theta_next
        du_tgt = r_next * math.cos(ang_next) - u_ref
        dv_tgt = r_next * math.sin(ang_next) - v_ref
        a[0] = float(np.clip(du_tgt / delta_uv, -1.0, 1.0))
        a[1] = float(np.clip(dv_tgt / delta_uv, -1.0, 1.0))
        # Gentle constant contact force so tip drops immediately on lip crossing (even no-chamfer).
        a[2] = float(np.clip((fn - target_rim_force) * 0.45, -0.8, 0.45))
        a[3] = float(np.clip(tu * 4.5, -0.65, 0.65))
        a[4] = float(np.clip(tv * 4.5, -0.65, 0.65))
        if is_non_circ:
            a[5] = float(np.clip(tau_ax * 8.0 + 0.55 * math.sin(ang_next * 3.0), -1.0, 1.0))
        if action_mode == "vices10d":
            a[6] = 0.55  # balanced lateral tracking on flat rim (keeps peaks low)
            a[7] = -0.65  # soft axial k_n ~ 370 N/m to keep rim force gentle
            a[8] = -0.70  # soft tilt compliance to match ±3.5° socket tilt
            a[9] = -0.70 if is_non_circ else 0.0
    else:
        # Free-air descent phase: keep p_ref near origin and approach gently.
        a[0] = float(np.clip(-u_ref * 120.0, -0.4, 0.4))
        a[1] = float(np.clip(-v_ref * 120.0, -0.4, 0.4))
        a[2] = -0.45
        if action_mode == "vices10d":
            a[6] = 0.30
            a[7] = -0.80  # very soft touchdown stiffness
            a[8] = -0.50
            a[9] = -0.50 if is_non_circ else 0.0

    return np.clip(a, -1.0, 1.0)


def collect_spiral_demos(
    num_episodes_per_kind: int = 8,
    *,
    profile: CurriculumProfile = "generalist",
    stage: int = 3,
    action_mode: ActionMode = "vices10d",
    base_mode: BaseMode = "compliant_axial",
    max_episode_steps: int = 500,
    spiral_pitch: float = 0.0014,
    spiral_speed: float = 0.014,
    seed: int = 1234,
) -> tuple[BCDataset, dict[str, float]]:
    """Collect successful demonstrations from the stateless Task-Frame spiral teacher."""
    stage_spec = build_curriculum_stages(profile)[int(stage)]
    kinds = list(stage_spec.workpiece_probs.keys())
    cfg = AssemblyGymConfig(
        action_mode=action_mode,
        base_mode=base_mode,
        curriculum_profile=profile,
        initial_stage=int(stage),
        max_episode_steps=max_episode_steps,
        include_privileged=False,
        workpiece_kinds=tuple(kinds),
        seed=seed,
    )
    ac = ResidualActionConfig(action_mode=action_mode)
    env = AssemblyGymEnv(cfg)
    states_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ok_by_kind: dict[str, list[float]] = {k: [] for k in kinds}
    try:
        for k_idx, kind in enumerate(kinds):
            for ep in range(num_episodes_per_kind):
                obs, _ = env.reset(
                    seed=seed + k_idx * 997 + ep * 31,
                    options={"stage": int(stage), "workpiece_kind": kind},
                )
                ep_s: list[np.ndarray] = []
                ep_h: list[np.ndarray] = []
                ep_a: list[np.ndarray] = []
                ok = False
                for _ in range(max_episode_steps):
                    a = spiral_teacher_action(
                        obs["state"],
                        action_mode=action_mode,
                        spiral_pitch=spiral_pitch,
                        spiral_speed=spiral_speed,
                        delta_uv=ac.delta_uv,
                        dt=ac.dt,
                    )
                    ep_s.append(obs["state"].copy())
                    ep_h.append(obs["history"].copy())
                    ep_a.append(a.copy())
                    obs, _, term, trunc, info = env.step(a)
                    if term or trunc:
                        ok = bool(info.get("is_success", False))
                        break
                ok_by_kind[kind].append(1.0 if ok else 0.0)
                if ok:
                    states_list.extend(ep_s)
                    hist_list.extend(ep_h)
                    act_list.extend(ep_a)
    finally:
        env.close()

    if not states_list:
        raise RuntimeError("collect_spiral_demos collected zero successful episodes.")
    stats = {k: float(np.mean(v)) for k, v in ok_by_kind.items()}
    return (
        BCDataset(
            states=np.stack(states_list, axis=0),
            histories=np.stack(hist_list, axis=0),
            actions=np.stack(act_list, axis=0),
        ),
        stats,
    )


def collect_admittance_demos(
    num_episodes: int = 8,
    *,
    action_mode: ActionMode = "vices10d",
    workpiece_kind: WorkpieceKind = "rod_chamf",
    seed: int = 1234,
) -> BCDataset:
    """Backward-compatible wrapper collecting demonstrations for a single workpiece kind."""
    ds, _ = collect_spiral_demos(
        num_episodes_per_kind=num_episodes,
        profile="rod_only" if workpiece_kind != "rect_chamf" else "generalist",
        stage=0 if workpiece_kind == "rod_chamf" else 2,
        action_mode=action_mode,
        seed=seed,
    )
    return ds


def pretrain_actor_bc(
    model: TemporalSE3ActorCritic,
    dataset: BCDataset,
    *,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str | torch.device = "cpu",
) -> float:
    """Supervised MSE behavior cloning on Actor mean only (Critic untouched)."""
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.actor_parameters(), lr=lr)
    s_all = torch.as_tensor(dataset.states, dtype=torch.float32, device=device)
    h_all = torch.as_tensor(dataset.histories, dtype=torch.float32, device=device)
    a_all = torch.as_tensor(dataset.actions, dtype=torch.float32, device=device)
    n = s_all.shape[0]
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        losses = []
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            mu = model.get_actor_dist(s_all[idx], h_all[idx]).mean
            loss = F.mse_loss(mu, a_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        last_loss = float(np.mean(losses))
    return last_loss


def warmup_critic_after_bc(
    trainer: AsymmetricPPOTrainer,
    *,
    num_iters: int = 10,
) -> dict[str, object]:
    """Freeze Actor and run Critic-only warm-up iterations prior to PPO updates."""
    return trainer.train(critic_warmup_iters=num_iters)
