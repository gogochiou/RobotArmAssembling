"""Pure PyTorch Asymmetric PPO trainer with Truncated GAE & curriculum (Rev 1.2).

Key guarantees:
- Native Dict rollout buffer storing raw unclipped ``a_raw`` for exact Gaussian
  ``log_prob`` and ratio computation, while sending ``clip(a_raw, -1, 1)`` to env.
- Exact **Truncated GAE Bootstrapping**:
  - ``terminated=True`` -> ``next_val = 0.0``, GAE resets.
  - ``truncated=True`` (and not terminated) -> ``next_val = V(info["final_observation"])``,
    GAE resets (zero leakage from post-auto-reset observation!).
- Optional Critic-only scalar ``ValueNormalizer`` (Actor inputs remain strictly
  fixed-scale with zero ``RunningMeanStd``).
- 4-stage curriculum auto-promotion synced across all ``SubprocAssemblyVecEnv`` workers.
- Structured TensorBoard + CSV/JSON logging and per-geometry deterministic evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from rl.domain_rand import (
    CurriculumProfile,
    CurriculumScheduler,
    WorkpieceKind,
    build_curriculum_stages,
    workpiece_kinds_for_profile,
)
from rl.gym_env import (
    AssemblyGymConfig,
    AssemblyGymEnv,
    SubprocAssemblyVecEnv,
    SyncAssemblyVecEnv,
    make_vec_env,
)
from rl.networks import (
    ActorCriticConfig,
    TemporalSE3ActorCritic,
    load_training_checkpoint,
    save_actor_checkpoint,
    save_training_checkpoint,
)
from rl.obs_builder import CRITIC_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM, SE3ObsConfig
from rl.residual_action import ActionMode, BaseMode, ResidualActionConfig
from rl.rewards import RewardConfig


@dataclass
class PPOConfig:
    """Hyperparameters for :class:`AsymmetricPPOTrainer`."""

    action_mode: ActionMode = "vices10d"
    base_mode: BaseMode = "compliant_axial"
    curriculum_profile: CurriculumProfile = "generalist"
    start_stage: int = 0
    num_envs: int = 12
    num_steps: int = 256
    total_steps: int = 2_000_000
    max_episode_steps: int = 300
    seated_dwell_steps: int = 3
    inertia_update_stride: int = 5

    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    anneal_lr: bool = True
    update_epochs: int = 5
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.0015
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    normalize_advantages: bool = True
    use_value_norm: bool = True
    init_sigma: float = 0.22
    max_sigma: float = 0.60
    reward_w_xy: float | None = None
    reward_w_peak: float | None = None

    # Curriculum promotion controls (uses stage_spec.promote_window / promote_success_rate).
    auto_promote: bool = True
    promote_window_override: int | None = None
    promote_success_override: float | None = None
    min_iters_per_stage: int = 10

    eval_interval_iters: int = 25
    eval_episodes_per_kind: int = 8
    save_interval_iters: int = 50
    log_dir: str = "outputs/phase6_train/run"
    output_ckpt: str = "checkpoints/phase6/model.pt"
    device: str = "auto"
    seed: int = 42


class ValueNormalizer:
    """EMA scalar return normalizer applied strictly to Critic targets/outputs."""

    def __init__(self, beta: float = 0.02, eps: float = 1e-4) -> None:
        self.beta = float(beta)
        self.eps = float(eps)
        self.mean: float = 0.0
        self.var: float = 1.0
        self.initialized: bool = False

    def update(self, returns: np.ndarray) -> None:
        arr = np.asarray(returns, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        if not self.initialized:
            self.mean = batch_mean
            self.var = max(batch_var, 1.0)
            self.initialized = True
        else:
            b = self.beta
            self.mean = (1.0 - b) * self.mean + b * batch_mean
            self.var = max((1.0 - b) * self.var + b * batch_var, 1e-2)

    @property
    def std(self) -> float:
        return math.sqrt(self.var + self.eps)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    def state_dict(self) -> dict[str, float]:
        return {
            "mean": float(self.mean),
            "var": float(self.var),
            "initialized": float(self.initialized),
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.initialized = bool(state["initialized"] > 0.5)


class DictRolloutBuffer:
    """On-policy Dict rollout buffer with exact Truncated GAE Bootstrapping."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        *,
        state_dim: int = STATE_DIM,
        history_len: int = HISTORY_LEN,
        history_dim: int = HISTORY_DIM,
        critic_dim: int = CRITIC_DIM,
        action_dim: int = 10,
    ) -> None:
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.action_dim = int(action_dim)

        self.states = np.zeros((num_steps, num_envs, state_dim), dtype=np.float32)
        self.histories = np.zeros((num_steps, num_envs, history_len, history_dim), dtype=np.float32)
        self.critics = np.zeros((num_steps, num_envs, critic_dim), dtype=np.float32)
        self.actions_raw = np.zeros((num_steps, num_envs, action_dim), dtype=np.float32)
        self.log_probs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.terminateds = np.zeros((num_steps, num_envs), dtype=bool)
        self.truncateds = np.zeros((num_steps, num_envs), dtype=bool)
        self.trunc_bootstrap_values = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)
        self._ptr = 0

    def reset(self) -> None:
        self._ptr = 0
        self.trunc_bootstrap_values.fill(0.0)

    def add(
        self,
        *,
        obs: dict[str, np.ndarray],
        action_raw: np.ndarray,
        log_prob: np.ndarray,
        reward: np.ndarray,
        value: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        trunc_bootstrap_value: np.ndarray | None = None,
    ) -> None:
        t = self._ptr
        self.states[t] = obs["state"]
        self.histories[t] = obs["history"]
        self.critics[t] = obs["critic"]
        self.actions_raw[t] = action_raw
        self.log_probs[t] = log_prob
        self.rewards[t] = reward
        self.values[t] = value
        self.terminateds[t] = terminated
        self.truncateds[t] = truncated
        if trunc_bootstrap_value is not None:
            self.trunc_bootstrap_values[t] = trunc_bootstrap_value
        else:
            self.trunc_bootstrap_values[t] = 0.0
        self._ptr += 1

    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute exact Truncated GAE advantages and returns in physical reward units.

        - Normal step: ``next_val = V(s_{t+1})``, GAE continues.
        - ``terminated=True``: ``next_val = 0.0``, GAE resets.
        - ``truncated=True`` (not terminated): ``next_val = V(s_final)``, GAE resets
          so the next auto-reset episode never leaks backward across the boundary.
        """
        last_val = np.asarray(last_values, dtype=np.float32).reshape(self.num_envs)
        last_gae = np.zeros(self.num_envs, dtype=np.float32)

        for t in reversed(range(self.num_steps)):
            base_next = last_val if t == self.num_steps - 1 else self.values[t + 1]
            term = self.terminateds[t]
            trunc = self.truncateds[t]
            next_val = np.where(
                term,
                0.0,
                np.where(trunc, self.trunc_bootstrap_values[t], base_next),
            )
            nonterminal_gae = (~(term | trunc)).astype(np.float32)
            delta = self.rewards[t] + float(gamma) * next_val - self.values[t]
            last_gae = delta + float(gamma) * float(gae_lambda) * nonterminal_gae * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def evaluate_policy(
    model: TemporalSE3ActorCritic,
    *,
    profile: CurriculumProfile,
    stage: int,
    action_mode: ActionMode,
    base_mode: BaseMode = "compliant_axial",
    num_episodes_per_kind: int = 8,
    max_episode_steps: int = 300,
    inertia_update_stride: int = 5,
    reward_cfg: RewardConfig | None = None,
    obs_cfg: SE3ObsConfig | None = None,
    action_cfg: ResidualActionConfig | None = None,
    seed: int = 9999,
) -> dict[str, Any]:
    """Run deterministic evaluation per workpiece kind in ``stage`` on a clean eval env."""
    stages = build_curriculum_stages(profile)
    stage_spec = stages[int(stage)]
    kinds = list(stage_spec.workpiece_probs.keys())

    resolved_obs_cfg = (
        SE3ObsConfig(include_privileged=False)
        if obs_cfg is None
        else replace(obs_cfg, include_privileged=False)
    )
    resolved_action_cfg = (
        ResidualActionConfig(action_mode=action_mode, base_mode=base_mode)
        if action_cfg is None
        else replace(action_cfg, action_mode=action_mode, base_mode=base_mode)
    )
    cfg = AssemblyGymConfig(
        action_mode=action_mode,
        base_mode=base_mode,
        curriculum_profile=profile,
        initial_stage=int(stage),
        max_episode_steps=max_episode_steps,
        include_privileged=False,
        inertia_update_stride=inertia_update_stride,
        reward_cfg=reward_cfg or RewardConfig(),
        obs_cfg=resolved_obs_cfg,
        action_cfg=resolved_action_cfg,
        workpiece_kinds=tuple(kinds),
        seed=seed,
    )
    eval_env = AssemblyGymEnv(cfg)
    was_training = model.training
    model.eval()
    per_kind: dict[str, dict[str, float]] = {}
    all_success: list[float] = []
    all_times: list[float] = []
    all_peaks: list[float] = []
    all_returns: list[float] = []
    total_illegal = 0

    try:
        for k_idx, kind in enumerate(kinds):
            succ_list: list[float] = []
            time_list: list[float] = []
            peak_list: list[float] = []
            ret_list: list[float] = []
            illegal_k = 0
            for ep in range(num_episodes_per_kind):
                ep_seed = seed + k_idx * 1009 + ep * 37
                obs, _ = eval_env.reset(
                    seed=ep_seed,
                    options={"stage": int(stage), "workpiece_kind": kind},
                )
                done = False
                ep_ret = 0.0
                steps = 0
                info: dict[str, Any] = {}
                while not done:
                    a = model.act_numpy(obs["state"], obs["history"], clip=True)
                    obs, r, term, trunc, info = eval_env.step(a)
                    ep_ret += float(r)
                    steps += 1
                    done = bool(term or trunc)
                ok = bool(info.get("is_success", False))
                pk = float(info.get("episode_peak_contact_force", 0.0))
                ill = int(info.get("illegal_collision_count", 0))
                succ_list.append(1.0 if ok else 0.0)
                if ok:
                    time_list.append(steps * 0.02)
                peak_list.append(pk)
                ret_list.append(ep_ret)
                illegal_k += ill

            per_kind[kind] = {
                "success_rate": float(np.mean(succ_list)) if succ_list else 0.0,
                "mean_insert_time_s": float(np.mean(time_list)) if time_list else float("nan"),
                "mean_peak_force_500hz": float(np.mean(peak_list)) if peak_list else 0.0,
                "p95_peak_force_500hz": float(np.percentile(peak_list, 95)) if peak_list else 0.0,
                "mean_return": float(np.mean(ret_list)) if ret_list else 0.0,
                "illegal_collisions": float(illegal_k),
            }
            all_success.extend(succ_list)
            all_times.extend(time_list)
            all_peaks.extend(peak_list)
            all_returns.extend(ret_list)
            total_illegal += illegal_k
    finally:
        eval_env.close()
        if was_training:
            model.train()

    return {
        "stage": int(stage),
        "stage_name": stage_spec.name,
        "overall_success_rate": float(np.mean(all_success)) if all_success else 0.0,
        "overall_mean_insert_time_s": float(np.mean(all_times)) if all_times else float("nan"),
        "overall_mean_peak_force_500hz": float(np.mean(all_peaks)) if all_peaks else 0.0,
        "overall_p95_peak_force_500hz": float(np.percentile(all_peaks, 95)) if all_peaks else 0.0,
        "overall_mean_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "overall_illegal_collisions": int(total_illegal),
        "per_kind": per_kind,
    }


class AsymmetricPPOTrainer:
    """Pure PyTorch Asymmetric PPO training loop with curriculum auto-promotion."""

    def __init__(
        self,
        ppo_cfg: PPOConfig,
        *,
        ac_cfg: ActorCriticConfig | None = None,
        obs_cfg: SE3ObsConfig | None = None,
        action_cfg: ResidualActionConfig | None = None,
        vec_env: SyncAssemblyVecEnv | SubprocAssemblyVecEnv | None = None,
    ) -> None:
        self.cfg = ppo_cfg
        self.device = resolve_device(ppo_cfg.device)
        torch.manual_seed(ppo_cfg.seed)
        np.random.seed(ppo_cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(ppo_cfg.seed)

        self.obs_cfg = obs_cfg or SE3ObsConfig(include_privileged=True)
        self.action_cfg = action_cfg or ResidualActionConfig(
            action_mode=ppo_cfg.action_mode,
            base_mode=ppo_cfg.base_mode,
        )
        action_dim = 6 if ppo_cfg.action_mode == "pose6d" else 10
        if ac_cfg is None:
            self.ac_cfg = ActorCriticConfig(
                state_dim=STATE_DIM,
                history_len=self.obs_cfg.history_len,
                history_dim=HISTORY_DIM,
                critic_dim=CRITIC_DIM,
                action_dim=action_dim,
                init_sigma=ppo_cfg.init_sigma,
                max_sigma=ppo_cfg.max_sigma,
            )
        else:
            self.ac_cfg = ac_cfg

        self.model = TemporalSE3ActorCritic(self.ac_cfg).to(self.device)
        # Lightweight CPU rollout mirror avoids synchronous B=N GPU round-trips
        # during env stepping while keeping all PPO updates on CUDA.
        self._rollout_model: TemporalSE3ActorCritic = (
            TemporalSE3ActorCritic(self.ac_cfg).to("cpu")
            if self.device.type == "cuda"
            else self.model
        )
        self._sync_rollout_model()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=ppo_cfg.learning_rate, eps=1e-5)
        self.value_norm = ValueNormalizer() if ppo_cfg.use_value_norm else None

        self.curriculum = CurriculumScheduler(
            profile=ppo_cfg.curriculum_profile,
            initial_stage=ppo_cfg.start_stage,
        )
        self._owns_env = vec_env is None
        reward_cfg = RewardConfig()
        if ppo_cfg.reward_w_xy is not None:
            reward_cfg.w_xy = float(ppo_cfg.reward_w_xy)
        if ppo_cfg.reward_w_peak is not None:
            reward_cfg.w_peak = float(ppo_cfg.reward_w_peak)
        self.reward_cfg = reward_cfg
        if vec_env is None:
            gym_cfg = AssemblyGymConfig(
                action_mode=ppo_cfg.action_mode,
                base_mode=ppo_cfg.base_mode,
                curriculum_profile=ppo_cfg.curriculum_profile,
                initial_stage=ppo_cfg.start_stage,
                max_episode_steps=ppo_cfg.max_episode_steps,
                seated_dwell_steps=ppo_cfg.seated_dwell_steps,
                include_privileged=True,
                inertia_update_stride=ppo_cfg.inertia_update_stride,
                reward_cfg=self.reward_cfg,
                obs_cfg=self.obs_cfg,
                action_cfg=self.action_cfg,
                workpiece_kinds=workpiece_kinds_for_profile(ppo_cfg.curriculum_profile),
                seed=ppo_cfg.seed,
            )
            self.vec_env = make_vec_env(ppo_cfg.num_envs, gym_cfg, seed=ppo_cfg.seed)
        else:
            self.vec_env = vec_env

        self.buffer = DictRolloutBuffer(
            num_steps=ppo_cfg.num_steps,
            num_envs=ppo_cfg.num_envs,
            state_dim=self.ac_cfg.state_dim,
            history_len=self.ac_cfg.history_len,
            history_dim=self.ac_cfg.history_dim,
            critic_dim=self.ac_cfg.critic_dim,
            action_dim=self.ac_cfg.action_dim,
        )

        self.log_dir = Path(ppo_cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.csv_path = self.log_dir / "metrics.csv"
        self._csv_header_written = self.csv_path.exists()

        self.global_step: int = 0
        self.iteration: int = 0
        self._stage_enter_iter: int = 0
        self._best_stage_reached: int = int(ppo_cfg.start_stage)
        self._best_stage_score: float = -1.0
        self._best_stage_eval: dict[str, Any] | None = None
        self._recent_ep_returns: deque[float] = deque(maxlen=100)
        self._recent_ep_succ: deque[float] = deque(maxlen=100)
        self._recent_ep_len_ok: deque[float] = deque(maxlen=100)
        self._recent_ep_peaks: deque[float] = deque(maxlen=100)
        self._stage_history: list[dict[str, Any]] = []
        self._extra_metadata: dict[str, Any] = {"init_method": "zero_init"}

    def _sync_rollout_model(self) -> None:
        if self._rollout_model is not self.model:
            self._rollout_model.load_state_dict(
                {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            )
            self._rollout_model.eval()

    def _obs_to_tensors(
        self, obs: dict[str, np.ndarray], *, device: torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        dev = self.device if device is None else device
        return {
            "state": torch.from_numpy(np.ascontiguousarray(obs["state"], dtype=np.float32)).to(dev),
            "history": torch.from_numpy(np.ascontiguousarray(obs["history"], dtype=np.float32)).to(dev),
            "critic": torch.from_numpy(np.ascontiguousarray(obs["critic"], dtype=np.float32)).to(dev),
        }

    def _predict_values_np(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        with torch.inference_mode():
            t = self._obs_to_tensors(obs, device=torch.device("cpu"))
            v = self._rollout_model.get_value(t["state"], t["history"], t["critic"])
            if self.value_norm is not None:
                v = self.value_norm.denormalize(v)
            return v.numpy().astype(np.float32)

    def _update_lr(self, progress: float) -> float:
        if not self.cfg.anneal_lr:
            return self.cfg.learning_rate
        if self.curriculum.stage < self.curriculum.num_stages - 1:
            # Keep full learning rate while still progressing through earlier curriculum stages
            # so Stage 1/2/3 geometry transitions never stall from premature LR decay.
            lr = self.cfg.learning_rate
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr
            return float(lr)
        lr = self.cfg.learning_rate + progress * (self.cfg.min_learning_rate - self.cfg.learning_rate)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return float(lr)

    def _promote_to_next_stage(self, trigger_source: str, trigger_sr: float) -> bool:
        old_stage = self.curriculum.stage
        if old_stage >= self.curriculum.num_stages - 1:
            return False
        new_stage = old_stage + 1
        self.curriculum.set_stage(new_stage)
        self.vec_env.set_curriculum_stage(new_stage)
        # Keep exploration alive when new offsets/geometries enter.
        with torch.no_grad():
            floor_log_std = math.log(max(self.ac_cfg.min_sigma, 0.20))
            self.model.log_std.data.clamp_(min=floor_log_std)
        self._sync_rollout_model()
        self._stage_enter_iter = self.iteration
        self._recent_ep_succ.clear()
        self._recent_ep_len_ok.clear()
        self._recent_ep_peaks.clear()
        self._recent_ep_returns.clear()
        event = {
            "from_stage": old_stage,
            "to_stage": new_stage,
            "iteration": self.iteration,
            "global_step": self.global_step,
            "trigger_source": trigger_source,
            "trigger_success_rate": float(trigger_sr),
        }
        self._stage_history.append(event)
        print(
            f"[Curriculum] PROMOTED Stage {old_stage} -> {new_stage} "
            f"({self.curriculum.stage_spec.name}) at iter={self.iteration}, "
            f"step={self.global_step:,}, {trigger_source}={trigger_sr:.3f}"
        )
        return True

    def _maybe_promote_stage(self) -> bool:
        if not self.cfg.auto_promote:
            return False
        if self.curriculum.stage >= self.curriculum.num_stages - 1:
            return False
        if (self.iteration - self._stage_enter_iter) < self.cfg.min_iters_per_stage:
            return False
        spec = self.curriculum.stage_spec
        window = (
            self.cfg.promote_window_override
            if self.cfg.promote_window_override is not None
            else spec.promote_window
        )
        thresh = (
            self.cfg.promote_success_override
            if self.cfg.promote_success_override is not None
            else spec.promote_success_rate
        )
        if len(self._recent_ep_succ) < window:
            return False
        recent = list(self._recent_ep_succ)[-window:]
        sr = float(sum(recent) / len(recent))
        if sr < thresh:
            return False
        return self._promote_to_next_stage("rolling_sr", sr)

    def _ppo_update(self, *, critic_only: bool = False) -> dict[str, float]:
        b = self.buffer
        batch_size = b.num_steps * b.num_envs
        mb_size = max(1, batch_size // self.cfg.num_minibatches)

        states = torch.as_tensor(b.states.reshape(batch_size, -1), device=self.device)
        histories = torch.as_tensor(
            b.histories.reshape(batch_size, self.ac_cfg.history_len, self.ac_cfg.history_dim),
            device=self.device,
        )
        critics = torch.as_tensor(b.critics.reshape(batch_size, -1), device=self.device)
        actions_raw = torch.as_tensor(b.actions_raw.reshape(batch_size, -1), device=self.device)
        old_log_probs = torch.as_tensor(b.log_probs.reshape(batch_size), device=self.device)
        returns_phys = torch.as_tensor(b.returns.reshape(batch_size), device=self.device)
        adv_raw = b.advantages.reshape(batch_size)

        if self.value_norm is not None:
            self.value_norm.update(b.returns)
            returns_target = self.value_norm.normalize(returns_phys)
        else:
            returns_target = returns_phys

        if self.cfg.normalize_advantages and adv_raw.size > 1:
            adv_t = (adv_raw - float(np.mean(adv_raw))) / (float(np.std(adv_raw)) + 1e-8)
        else:
            adv_t = adv_raw
        advantages = torch.as_tensor(adv_t, dtype=torch.float32, device=self.device)

        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        clip_fracs: list[float] = []
        approx_kls: list[float] = []
        early_stop = False

        for _epoch in range(self.cfg.update_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                if idx.numel() == 0:
                    continue
                if critic_only:
                    v_pred = self.model.get_value(states[idx], histories[idx], critics[idx])
                    v_loss = 0.5 * ((v_pred - returns_target[idx]) ** 2).mean()
                    loss = self.cfg.vf_coef * v_loss
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.critic_parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    v_losses.append(float(v_loss.item()))
                    continue

                obs_mb = {
                    "state": states[idx],
                    "history": histories[idx],
                    "critic": critics[idx],
                }
                _, new_log_prob, entropy, v_pred = self.model.get_action_and_value(
                    obs_mb, action=actions_raw[idx]
                )
                log_ratio = new_log_prob - old_log_probs[idx]
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean().item())

                mb_adv = advantages[idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((v_pred - returns_target[idx]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - self.cfg.ent_coef * ent_loss + self.cfg.vf_coef * v_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Separate clipping so Critic value spikes at stage promotion never squash Actor updates.
                nn.utils.clip_grad_norm_(self.model.actor_parameters(), self.cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.model.critic_parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent_loss.item()))
                clip_fracs.append(clip_frac)
                approx_kls.append(approx_kl)

            if (not critic_only) and self.cfg.target_kl is not None and approx_kls:
                if float(np.mean(approx_kls[-max(1, batch_size // mb_size) :])) > 1.5 * self.cfg.target_kl:
                    early_stop = True
                    break

        _ = early_stop
        with torch.no_grad():
            std_clamped = torch.exp(
                torch.clamp(
                    self.model.log_std,
                    math.log(self.ac_cfg.min_sigma),
                    math.log(self.ac_cfg.max_sigma),
                )
            )
            mean_sigma = float(std_clamped.mean().item())

        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "explained_variance": _explained_variance(
                b.values.reshape(-1), b.returns.reshape(-1)
            ),
            "mean_sigma": mean_sigma,
        }

    def _log_metrics(self, row: dict[str, float]) -> None:
        step = int(row["global_step"])
        for k, v in row.items():
            if k != "global_step" and math.isfinite(v):
                self.writer.add_scalar(f"train/{k}", v, step)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)

    def _save_best_or_final_actor(self, eval_res: dict[str, Any] | None = None) -> None:
        meta = {
            "action_mode": self.cfg.action_mode,
            "base_mode": self.cfg.base_mode,
            "curriculum_profile": self.cfg.curriculum_profile,
            "stage": self.curriculum.stage,
            "global_step": self.global_step,
            "iteration": self.iteration,
            "stage_history": self._stage_history,
            "eval_summary": eval_res,
            **self._extra_metadata,
        }
        save_actor_checkpoint(
            self.cfg.output_ckpt,
            self.model,
            obs_cfg=self.obs_cfg,
            action_cfg=self.action_cfg,
            metadata=meta,
        )

    def save_resume(self, path: str | Path | None = None) -> Path:
        ckpt_path = self.log_dir / "resume_latest.pt" if path is None else Path(path)
        trainer_state = {
            "global_step": self.global_step,
            "iteration": self.iteration,
            "stage": self.curriculum.stage,
            "stage_enter_iter": self._stage_enter_iter,
            "stage_history": self._stage_history,
            "best_stage_reached": self._best_stage_reached,
            "best_stage_score": self._best_stage_score,
            "best_stage_eval": self._best_stage_eval,
            "ppo_cfg": asdict(self.cfg),
        }
        return save_training_checkpoint(
            ckpt_path,
            self.model,
            self.optimizer,
            obs_cfg=self.obs_cfg,
            action_cfg=self.action_cfg,
            trainer_state=trainer_state,
            value_norm_state=None if self.value_norm is None else self.value_norm.state_dict(),
        )

    def load_resume(self, path: str | Path) -> None:
        payload = load_training_checkpoint(path, device=self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        ts = payload["trainer_state"]
        self.global_step = int(ts["global_step"])
        self.iteration = int(ts["iteration"])
        self._stage_enter_iter = int(ts["stage_enter_iter"])
        self._stage_history = list(ts.get("stage_history", []))
        self._best_stage_reached = int(ts.get("best_stage_reached", ts.get("stage", 0)))
        self._best_stage_score = float(ts.get("best_stage_score", ts.get("best_stage3_score", -1.0)))
        self._best_stage_eval = ts.get("best_stage_eval", ts.get("best_stage3_eval"))
        stage = int(ts["stage"])
        self.curriculum.set_stage(stage)
        self.vec_env.set_curriculum_stage(stage)
        if self.value_norm is not None and payload.get("value_norm_state") is not None:
            self.value_norm.load_state_dict(payload["value_norm_state"])
        self._sync_rollout_model()

    def train(self, *, critic_warmup_iters: int = 0) -> dict[str, Any]:
        """Execute PPO training loop until ``global_step >= cfg.total_steps``."""
        self._sync_rollout_model()
        obs, _ = self.vec_env.reset(seed=self.cfg.seed)
        start_global_step = self.global_step
        num_iters_target = max(
            1, math.ceil((self.cfg.total_steps - self.global_step) / (self.cfg.num_steps * self.cfg.num_envs))
        )
        t_start = time.perf_counter()

        try:
            for local_iter in range(num_iters_target + critic_warmup_iters):
                is_critic_warmup = local_iter < critic_warmup_iters
                t_iter = time.perf_counter()
                progress = min(1.0, self.global_step / max(1, self.cfg.total_steps))
                lr = self._update_lr(progress) if not is_critic_warmup else self.cfg.learning_rate

                self.buffer.reset()
                for _step in range(self.cfg.num_steps):
                    with torch.inference_mode():
                        obs_t = self._obs_to_tensors(obs, device=torch.device("cpu"))
                        a_raw_t, logp_t, _, val_t = self._rollout_model.get_action_and_value(obs_t)
                        if self.value_norm is not None:
                            val_t = self.value_norm.denormalize(val_t)

                    a_raw_np = a_raw_t.numpy().astype(np.float32)
                    a_env = np.clip(a_raw_np, -1.0, 1.0)
                    logp_np = logp_t.numpy().astype(np.float32)
                    val_np = val_t.numpy().astype(np.float32)

                    next_obs, rewards, terminateds, truncateds, infos = self.vec_env.step(a_env)

                    # Exact Truncated GAE bootstrap values from info["final_observation"].
                    trunc_boot = np.zeros(self.cfg.num_envs, dtype=np.float32)
                    trunc_indices = [
                        i
                        for i in range(self.cfg.num_envs)
                        if bool(truncateds[i]) and not bool(terminateds[i])
                    ]
                    if trunc_indices:
                        final_batch = {
                            k: np.stack([infos[i]["final_observation"][k] for i in trunc_indices], axis=0)
                            for k in ("state", "history", "critic")
                        }
                        boot_vals = self._predict_values_np(final_batch)
                        for idx_pos, env_i in enumerate(trunc_indices):
                            trunc_boot[env_i] = boot_vals[idx_pos]

                    self.buffer.add(
                        obs=obs,
                        action_raw=a_raw_np,
                        log_prob=logp_np,
                        reward=rewards,
                        value=val_np,
                        terminated=terminateds,
                        truncated=truncateds,
                        trunc_bootstrap_value=trunc_boot,
                    )

                    for i in range(self.cfg.num_envs):
                        ep = infos[i].get("episode")
                        if ep is not None:
                            self._recent_ep_returns.append(float(ep["r"]))
                            self._recent_ep_succ.append(1.0 if ep["is_success"] else 0.0)
                            self._recent_ep_peaks.append(float(ep["peak_force_500hz"]))
                            if ep["is_success"]:
                                self._recent_ep_len_ok.append(float(ep["l"]) * 0.02)

                    obs = next_obs
                    self.global_step += self.cfg.num_envs

                last_vals = self._predict_values_np(obs)
                self.buffer.compute_returns_and_advantages(
                    last_vals,
                    gamma=self.cfg.gamma,
                    gae_lambda=self.cfg.gae_lambda,
                )

                stats = self._ppo_update(critic_only=is_critic_warmup)
                self._sync_rollout_model()
                self.iteration += 1

                iter_dt = max(time.perf_counter() - t_iter, 1e-6)
                sps = (self.cfg.num_steps * self.cfg.num_envs) / iter_dt
                ep_ret = float(np.mean(self._recent_ep_returns)) if self._recent_ep_returns else 0.0
                sr = float(np.mean(self._recent_ep_succ)) if self._recent_ep_succ else 0.0
                avg_t = float(np.mean(self._recent_ep_len_ok)) if self._recent_ep_len_ok else 0.0
                p95_pk = float(np.percentile(self._recent_ep_peaks, 95)) if self._recent_ep_peaks else 0.0

                row = {
                    "global_step": float(self.global_step),
                    "iteration": float(self.iteration),
                    "curriculum_stage": float(self.curriculum.stage),
                    "episode_return": ep_ret,
                    "success_rate": sr,
                    "avg_insert_time_s": avg_t,
                    "p95_peak_force_500hz": p95_pk,
                    "steps_per_sec": sps,
                    "lr": lr,
                    **stats,
                }
                self._log_metrics(row)

                if self.iteration % 5 == 0 or is_critic_warmup or self.iteration == 1:
                    elapsed = time.perf_counter() - t_start
                    tag = "WARM" if is_critic_warmup else f"S{self.curriculum.stage}"
                    print(
                        f"[{tag}] iter={self.iteration:4d} step={self.global_step:9,d} "
                        f"sps={sps:6.0f} ret={ep_ret:7.2f} sr={sr:5.2f} "
                        f"t_ok={avg_t:4.2f}s p95F={p95_pk:5.1f}N "
                        f"sig={stats['mean_sigma']:.3f} kl={stats['approx_kl']:.4f} "
                        f"ev={stats['explained_variance']:.3f} ({elapsed:.0f}s)"
                    )

                if not is_critic_warmup:
                    self._maybe_promote_stage()

                if (
                    self.cfg.eval_interval_iters > 0
                    and not is_critic_warmup
                    and self.iteration % self.cfg.eval_interval_iters == 0
                ):
                    eval_res = evaluate_policy(
                        self.model,
                        profile=self.cfg.curriculum_profile,
                        stage=self.curriculum.stage,
                        action_mode=self.cfg.action_mode,
                        base_mode=self.cfg.base_mode,
                        num_episodes_per_kind=self.cfg.eval_episodes_per_kind,
                        max_episode_steps=self.cfg.max_episode_steps,
                        inertia_update_stride=self.cfg.inertia_update_stride,
                        reward_cfg=self.reward_cfg,
                        obs_cfg=self.obs_cfg,
                        action_cfg=self.action_cfg,
                        seed=self.cfg.seed + 5000,
                    )
                    self.writer.add_scalar(
                        "eval/success_rate", eval_res["overall_success_rate"], self.global_step
                    )
                    self.writer.add_scalar(
                        "eval/p95_peak_force_500hz",
                        eval_res["overall_p95_peak_force_500hz"],
                        self.global_step,
                    )
                    print(
                        f"  [EVAL S{self.curriculum.stage}] sr={eval_res['overall_success_rate']:.3f} "
                        f"t={eval_res['overall_mean_insert_time_s']:.2f}s "
                        f"p95F={eval_res['overall_p95_peak_force_500hz']:.1f}N "
                        f"ill={eval_res['overall_illegal_collisions']}"
                    )
                    if len(eval_res["per_kind"]) > 1:
                        pk_str = " ".join(
                            f"{k}:{v['success_rate']:.2f}({v['p95_peak_force_500hz']:.0f}N)"
                            for k, v in eval_res["per_kind"].items()
                        )
                        print(f"    per_kind: {pk_str}")
                    # Save best checkpoint on highest stage reached so noisy final eval never regresses it.
                    cur_stage = self.curriculum.stage
                    score = (
                        eval_res["overall_success_rate"]
                        - 0.002 * eval_res["overall_p95_peak_force_500hz"]
                        - 0.02 * (
                            eval_res["overall_mean_insert_time_s"]
                            if math.isfinite(eval_res["overall_mean_insert_time_s"])
                            else 10.0
                        )
                    )
                    if cur_stage > self._best_stage_reached or (
                        cur_stage == self._best_stage_reached and score >= self._best_stage_score
                    ):
                        self._best_stage_reached = cur_stage
                        self._best_stage_score = score
                        self._best_stage_eval = eval_res
                        self._save_best_or_final_actor(eval_res)
                    # Promote on deterministic eval success rate too (we deploy mu, not noisy exploration!).
                    if (
                        self.cfg.auto_promote
                        and cur_stage < self.curriculum.num_stages - 1
                        and (self.iteration - self._stage_enter_iter) >= self.cfg.min_iters_per_stage
                    ):
                        thresh = (
                            self.cfg.promote_success_override
                            if self.cfg.promote_success_override is not None
                            else self.curriculum.stage_spec.promote_success_rate
                        )
                        if eval_res["overall_success_rate"] >= thresh:
                            self._promote_to_next_stage("eval_sr", eval_res["overall_success_rate"])

                if self.cfg.save_interval_iters > 0 and self.iteration % self.cfg.save_interval_iters == 0:
                    self.save_resume()

            # Final deterministic evaluation on current stage.
            final_eval = evaluate_policy(
                self.model,
                profile=self.cfg.curriculum_profile,
                stage=self.curriculum.stage,
                action_mode=self.cfg.action_mode,
                base_mode=self.cfg.base_mode,
                num_episodes_per_kind=max(self.cfg.eval_episodes_per_kind, 12),
                max_episode_steps=self.cfg.max_episode_steps,
                inertia_update_stride=self.cfg.inertia_update_stride,
                reward_cfg=self.reward_cfg,
                obs_cfg=self.obs_cfg,
                action_cfg=self.action_cfg,
                seed=self.cfg.seed + 7777,
            )
            wall_s = time.perf_counter() - t_start
            if (
                self._best_stage_eval is not None
                and self._best_stage_reached >= self.curriculum.stage
                and final_eval["overall_success_rate"] < self._best_stage_eval["overall_success_rate"]
            ):
                chosen_eval = self._best_stage_eval
            else:
                chosen_eval = final_eval
                self._save_best_or_final_actor(final_eval)
            self.save_resume()

            steps_done = self.global_step - start_global_step
            summary = {
                "ppo_cfg": asdict(self.cfg),
                "global_step": self.global_step,
                "steps_this_run": steps_done,
                "iterations": self.iteration,
                "wall_time_s": wall_s,
                "avg_steps_per_sec": steps_done / max(wall_s, 1e-6),
                "final_stage": self.curriculum.stage,
                "stage_history": self._stage_history,
                "final_eval": final_eval,
                "best_stage_reached": self._best_stage_reached,
                "best_stage_eval": self._best_stage_eval,
                "saved_ckpt": str(self.cfg.output_ckpt),
                "saved_eval": chosen_eval,
            }
            (self.log_dir / "eval_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            return summary
        finally:
            self.writer.flush()
            self.writer.close()

    def close(self) -> None:
        self.writer.close()
        if self._owns_env:
            self.vec_env.close()
