"""Pure PyTorch Asymmetric Temporal SE(3) Actor-Critic for Phase 6 RL (Rev 1.2).

Strict architecture guarantees (Locked Q5):
- ZERO parameter sharing between Actor and Critic: independent 1D-CNN history
  encoders, independent trunks, and independent heads.
- Actor inputs: ``state (B, 44)`` + ``history (B, 16, 12)`` (strictly no-vision).
- Critic inputs: ``state (B, 44)`` + ``history (B, 16, 12)`` + ``critic (B, 24)``.
- Unbounded Gaussian head ``Normal(mu, sigma)`` with learnable state-independent
  ``log_std`` (initial ``sigma = 0.22``), orthogonal zero-init mean layer
  (``gain = 0.01, bias = 0.0``), NO ``tanh`` squashing.
- Standalone actor-only checkpoint save/load embedding ``ActorCriticConfig``,
  ``SE3ObsConfig``, and ``ResidualActionConfig`` for Phase 6.3 deployment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rl.obs_builder import CRITIC_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM, SE3ObsConfig
from rl.residual_action import ResidualActionConfig


@dataclass
class ActorCriticConfig:
    """Architecture and exploration hyperparameters for :class:`TemporalSE3ActorCritic`."""

    state_dim: int = STATE_DIM
    history_len: int = HISTORY_LEN
    history_dim: int = HISTORY_DIM
    critic_dim: int = CRITIC_DIM
    action_dim: int = 10

    history_emb_dim: int = 64
    actor_hidden_dims: tuple[int, ...] = (256, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (256, 256, 128)
    activation: str = "silu"

    init_sigma: float = 0.22
    min_sigma: float = 0.04
    max_sigma: float = 0.60
    actor_output_gain: float = 0.01

    def __post_init__(self) -> None:
        if self.action_dim not in (6, 10):
            raise ValueError(f"action_dim must be 6 or 10, got {self.action_dim}.")
        if not (0.0 < self.min_sigma <= self.init_sigma <= self.max_sigma):
            raise ValueError(
                f"Expected 0 < min_sigma <= init_sigma <= max_sigma, got "
                f"({self.min_sigma}, {self.init_sigma}, {self.max_sigma})."
            )
        if self.activation not in ("silu", "tanh", "elu"):
            raise ValueError(
                f"activation must be 'silu', 'tanh', or 'elu', got {self.activation!r}."
            )


def _make_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation: {name!r}")


def _ortho_init(module: nn.Module, gain: float) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class CausalTemporalConvEncoder(nn.Module):
    """Causal 1D-CNN encoder mapping ``(B, T, D)`` contact history to ``(B, out_dim)``."""

    def __init__(
        self,
        in_dim: int = HISTORY_DIM,
        out_dim: int = 64,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, 32, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=0)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=0)
        self.act = _make_activation(activation)
        self.proj = nn.Linear(128, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        gain = math.sqrt(2.0)
        _ortho_init(self.conv1, gain)
        _ortho_init(self.conv2, gain)
        _ortho_init(self.conv3, gain)
        _ortho_init(self.proj, 1.0)

    @staticmethod
    def _causal_left_pad(length: int, kernel_size: int, stride: int) -> int:
        """Exact right-aligned causal left padding so the rightmost timestep is never dropped."""
        return (kernel_size - 1) - ((int(length) - 1) % stride)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: (B, T, D) -> (B, D, T)
        x = history.transpose(1, 2)
        # Dynamic right-aligned causal left-padding (stride=2 on even T needs pad=1, not 2,
        # otherwise Conv1d drops the newest timestep(s) completely).
        for conv in (self.conv1, self.conv2, self.conv3):
            pad_l = self._causal_left_pad(x.shape[-1], conv.kernel_size[0], conv.stride[0])
            x = self.act(conv(F.pad(x, (pad_l, 0))))
        avg_pool = x.mean(dim=-1)
        last_step = x[:, :, -1]
        feat = torch.cat([avg_pool, last_step], dim=-1)
        return self.act(self.norm(self.proj(feat)))


def _build_mlp(
    in_dim: int,
    hidden_dims: tuple[int, ...],
    activation: str,
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
    curr = in_dim
    gain = math.sqrt(2.0) if activation != "tanh" else 5.0 / 3.0
    for h in hidden_dims:
        lin = nn.Linear(curr, h)
        _ortho_init(lin, gain)
        layers.append(lin)
        layers.append(_make_activation(activation))
        curr = h
    return nn.Sequential(*layers), curr


class TemporalSE3ActorCritic(nn.Module):
    """Strictly decoupled Asymmetric Actor-Critic with independent 1D-CNN encoders."""

    def __init__(self, cfg: ActorCriticConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ActorCriticConfig()
        c = self.cfg

        # Actor branch (100% independent parameters, strictly no-vision).
        self.actor_history_enc = CausalTemporalConvEncoder(
            in_dim=c.history_dim,
            out_dim=c.history_emb_dim,
            activation=c.activation,
        )
        actor_in = c.state_dim + c.history_emb_dim
        self.actor_trunk, actor_feat_dim = _build_mlp(
            actor_in, c.actor_hidden_dims, c.activation
        )
        self.actor_mean = nn.Linear(actor_feat_dim, c.action_dim)
        _ortho_init(self.actor_mean, c.actor_output_gain)
        self.log_std = nn.Parameter(
            torch.full((c.action_dim,), math.log(c.init_sigma), dtype=torch.float32)
        )

        # Critic branch (100% independent parameters, sees privileged critic vector).
        self.critic_history_enc = CausalTemporalConvEncoder(
            in_dim=c.history_dim,
            out_dim=c.history_emb_dim,
            activation=c.activation,
        )
        critic_in = c.state_dim + c.history_emb_dim + c.critic_dim
        self.critic_trunk, critic_feat_dim = _build_mlp(
            critic_in, c.critic_hidden_dims, c.activation
        )
        self.critic_head = nn.Linear(critic_feat_dim, 1)
        _ortho_init(self.critic_head, 1.0)

        self._min_log_std = math.log(c.min_sigma)
        self._max_log_std = math.log(c.max_sigma)

    def actor_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate strictly over Actor parameters (zero overlap with Critic)."""
        yield from self.actor_history_enc.parameters()
        yield from self.actor_trunk.parameters()
        yield from self.actor_mean.parameters()
        yield self.log_std

    def critic_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate strictly over Critic parameters (zero overlap with Actor)."""
        yield from self.critic_history_enc.parameters()
        yield from self.critic_trunk.parameters()
        yield from self.critic_head.parameters()

    def _actor_mean_and_std(
        self, state: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_emb = self.actor_history_enc(history)
        x = torch.cat([state, h_emb], dim=-1)
        mu = self.actor_mean(self.actor_trunk(x))
        clamped_log_std = torch.clamp(self.log_std, self._min_log_std, self._max_log_std)
        std = torch.exp(clamped_log_std).expand_as(mu)
        return mu, std

    def get_actor_dist(self, state: torch.Tensor, history: torch.Tensor) -> Normal:
        mu, std = self._actor_mean_and_std(state, history)
        return Normal(mu, std)

    def get_value(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
        critic: torch.Tensor,
    ) -> torch.Tensor:
        h_c = self.critic_history_enc(history)
        x = torch.cat([state, h_c, critic], dim=-1)
        return self.critic_head(self.critic_trunk(x)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(a_raw, log_prob, entropy, value)`` using unbounded Gaussian."""
        state = obs["state"]
        history = obs["history"]
        critic = obs["critic"]

        dist = self.get_actor_dist(state, history)
        if action is None:
            a_raw = dist.mean if deterministic else dist.sample()
        else:
            a_raw = action
        log_prob = dist.log_prob(a_raw).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(state, history, critic)
        return a_raw, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        """Fast actor-only deterministic mean ``mu(state, history)`` (no critic input)."""
        mu, _ = self._actor_mean_and_std(state, history)
        return mu

    @torch.no_grad()
    def act_numpy(
        self,
        state: np.ndarray,
        history: np.ndarray,
        *,
        clip: bool = True,
    ) -> np.ndarray:
        """Single-step CPU/device numpy deterministic inference helper (no critic input)."""
        device = self.log_std.device
        s_t = torch.as_tensor(state, dtype=torch.float32, device=device)
        h_t = torch.as_tensor(history, dtype=torch.float32, device=device)
        squeeze = s_t.ndim == 1
        if squeeze:
            s_t = s_t.unsqueeze(0)
            h_t = h_t.unsqueeze(0)
        mu = self.act_deterministic(s_t, h_t)
        if clip:
            mu = torch.clamp(mu, -1.0, 1.0)
        out = mu.detach().cpu().numpy().astype(np.float32)
        return out[0] if squeeze else out

    def actor_state_dict(self) -> dict[str, torch.Tensor]:
        """Export strictly Actor tensors (zero Critic weights)."""
        full = self.state_dict()
        return {
            k: v.detach().cpu().clone()
            for k, v in full.items()
            if k.startswith(("actor_history_enc.", "actor_trunk.", "actor_mean.")) or k == "log_std"
        }

    def load_actor_state_dict(self, actor_sd: dict[str, torch.Tensor]) -> None:
        """Strictly validate and load Actor-only parameters."""
        expected = {
            k
            for k in self.state_dict().keys()
            if k.startswith(("actor_history_enc.", "actor_trunk.", "actor_mean.")) or k == "log_std"
        }
        got = set(actor_sd.keys())
        missing = expected - got
        unexpected = got - expected
        if missing or unexpected:
            raise ValueError(
                f"Actor state dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}."
            )
        current = self.state_dict()
        current.update(actor_sd)
        self.load_state_dict(current, strict=True)


def _tupleize_fields(d: dict[str, Any], cls: type[Any]) -> dict[str, Any]:
    """Convert JSON/serialized list fields back to tuples matching dataclass defaults."""
    import dataclasses

    out = dict(d)
    defaults = cls()
    for f in dataclasses.fields(cls):
        if f.name in out and isinstance(getattr(defaults, f.name), tuple) and isinstance(out[f.name], list):
            out[f.name] = tuple(out[f.name])
    return out


def save_actor_checkpoint(
    path: str | Path,
    model: TemporalSE3ActorCritic,
    *,
    obs_cfg: SE3ObsConfig,
    action_cfg: ResidualActionConfig,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a standalone actor-only checkpoint for Phase 6.3 deployment."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "phase6_actor_v1",
        "actor_state_dict": model.actor_state_dict(),
        "actor_critic_cfg": asdict(model.cfg),
        "obs_cfg": asdict(obs_cfg),
        "action_cfg": asdict(action_cfg),
        "metadata": {} if metadata is None else dict(metadata),
    }
    torch.save(payload, p)
    return p


def load_actor_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[TemporalSE3ActorCritic, SE3ObsConfig, ResidualActionConfig, dict[str, Any]]:
    """Load a standalone actor-only checkpoint onto ``device`` (no Critic dependency)."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    ac_dict = _tupleize_fields(payload["actor_critic_cfg"], ActorCriticConfig)
    obs_dict = _tupleize_fields(payload["obs_cfg"], SE3ObsConfig)
    act_dict = _tupleize_fields(payload["action_cfg"], ResidualActionConfig)

    ac_cfg = ActorCriticConfig(**ac_dict)
    obs_cfg = SE3ObsConfig(**obs_dict)
    action_cfg = ResidualActionConfig(**act_dict)

    model = TemporalSE3ActorCritic(ac_cfg).to(device)
    model.load_actor_state_dict(payload["actor_state_dict"])
    model.eval()
    return model, obs_cfg, action_cfg, dict(payload.get("metadata", {}))


def save_training_checkpoint(
    path: str | Path,
    model: TemporalSE3ActorCritic,
    optimizer: torch.optim.Optimizer,
    *,
    obs_cfg: SE3ObsConfig,
    action_cfg: ResidualActionConfig,
    trainer_state: dict[str, Any],
    value_norm_state: dict[str, float] | None = None,
) -> Path:
    """Save full training checkpoint (Actor + Critic + Optimizer + Curriculum) for resume."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "phase6_train_v1",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "actor_critic_cfg": asdict(model.cfg),
        "obs_cfg": asdict(obs_cfg),
        "action_cfg": asdict(action_cfg),
        "trainer_state": dict(trainer_state),
        "value_norm_state": value_norm_state,
    }
    torch.save(payload, p)
    return p


def load_training_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load full resume checkpoint payload onto ``device``."""
    return torch.load(Path(path), map_location=device, weights_only=False)
