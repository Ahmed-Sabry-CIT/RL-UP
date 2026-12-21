"""Multi-Agent Reinforcement Learning algorithms for JointFSDAEnv.

Implements three distinct cooperative MARL algorithms under a shared interface
for rigorous head-to-head comparison (Phase 2 & Phase 3 Grading Criteria):

1. ``MAPPOTrainer``  — CTDE Multi-Agent Proximal Policy Optimization (On-Policy,
   centralized critic over full global state s_t, clipped surrogate objective, GAE).
2. ``MAA2CTrainer``  — CTDE Multi-Agent Advantage Actor-Critic (On-Policy,
   centralized critic, single-step actor-critic update without PPO clipping).
3. ``MADQNTrainer``  — Multi-Agent Branching Double DQN (Off-Policy value-based
   RL with Dueling Branching Q-network for MultiBinary FS, Dueling Double DQN
   for discrete DA, experience replay buffer, and soft Polyak target networks).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from integration import (
    Agent2Config,
    DA,
    DAActionSpace,
    DAPolicyNetwork,
    FS,
    FeatureSelectionActor,
    decode_da,
)
from trainer import gae


# --------------------------------------------------------------------- Config
@dataclass
class MARLConfig:
    """Unified hyperparameters across MAPPO, MA-A2C, and MA-BDQN."""

    algorithm: str = "mappo"  # "mappo" | "maa2c" | "madqn"
    updates: int = 12
    episodes_per_update: int = 3
    # Policy gradient / PPO / A2C parameters
    epochs: int = 4
    batch_size: int = 32
    lr: float = 3e-4
    critic_lr: float = 1e-3
    discount: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.015
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    # DQN parameters
    replay_capacity: int = 4096
    dqn_batch_size: int = 32
    dqn_updates_per_collect: int = 8
    tau: float = 0.05
    eps_start: float = 0.85
    eps_end: float = 0.05
    seed: int = 42


# ------------------------------------------- Branching Dueling Q-Networks (DQN)
class BranchingDuelingFSQNet(nn.Module):
    """Factored Dueling Q-network for ``MultiBinary(F)`` feature selection.

    Follows Branching Dueling Q-Network (Tavakoli et al., AAAI 2018): shares a
    permutation-equivariant per-feature encoder and global context stream, then
    outputs a shared state-value ``V(o)`` and per-feature binary advantages
    ``A_j(o, a_j in {0, 1})``, yielding ``Q_j(o, a_j)`` of shape ``(B, F, 2)``.
    """

    def __init__(self, hidden: int = 64, feature_dim: int = 32) -> None:
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, feature_dim),
            nn.ReLU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(4, feature_dim),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(feature_dim, 1)
        self.adv_head = nn.Linear(feature_dim, 2)
        # Mild initial bias towards keeping ~60% of features (inside 30-60% reduction)
        nn.init.constant_(self.adv_head.bias, 0.0)
        with torch.no_grad():
            self.adv_head.bias[1] = math.log(0.6 / 0.4) * 0.25
        self.importance_gain = nn.Parameter(torch.tensor(float(np.log(np.expm1(0.4)))))
        self.redundancy_gain = nn.Parameter(torch.tensor(float(np.log(np.expm1(0.4)))))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        x = obs.unsqueeze(0) if squeeze else obs
        n_features = (x.shape[-1] - 4) // 3
        features = x[:, : 3 * n_features].reshape(x.shape[0], 3, n_features).transpose(1, 2)
        scalars = x[:, 3 * n_features :]
        importance = features[..., 1]
        redundancy = features[..., 2]

        context = self.context_encoder(scalars).unsqueeze(1)
        h = self.trunk(self.feature_encoder(features) + context)  # (B, F, d)

        v = self.value_head(h.mean(dim=1)).unsqueeze(-1)  # (B, 1, 1)
        adv = self.adv_head(h)  # (B, F, 2)

        # Structured SHAP/redundancy prior favouring keep (action 1) for high-SHAP, low-redundancy
        g_imp = F.softplus(self.importance_gain)
        g_red = F.softplus(self.redundancy_gain)
        imp_c = importance - importance.mean(dim=-1, keepdim=True)
        red_c = redundancy - redundancy.mean(dim=-1, keepdim=True)
        prior = g_imp * (imp_c * n_features) - g_red * red_c
        adv = adv + torch.stack([-0.5 * prior, 0.5 * prior], dim=-1)

        q = v + (adv - adv.mean(dim=-1, keepdim=True))  # (B, F, 2)
        return q.squeeze(0) if squeeze else q

    def keep_logits(self, obs: torch.Tensor) -> torch.Tensor:
        """Margin Q(keep) - Q(prune), compatible with Bernoulli/saliency XAI."""
        q = self.forward(obs)
        return q[..., 1] - q[..., 0]


class DuelingDAQNet(nn.Module):
    """Dueling Q-network for Agent 2's discrete masked augmentation catalog."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        squeeze = state.dim() == 1
        x = state.unsqueeze(0) if squeeze else state
        h = self.encoder(x)
        v = self.value_head(h)
        adv = self.adv_head(h)
        q = v + (adv - adv.mean(dim=-1, keepdim=True))
        return q.squeeze(0) if squeeze else q


# --------------------------------------------------------- Shared Base Helpers
def _build_centralized_critic(state_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(state_dim, 128),
        nn.Tanh(),
        nn.Linear(128, 64),
        nn.Tanh(),
        nn.Linear(64, 1),
    )


def _valid_da_mask(env: Any, space: DAActionSpace) -> torch.Tensor:
    sizes = np.bincount(env.train_cluster[env.y_train == 1], minlength=env.K)
    return torch.as_tensor(space.valid_action_mask(sizes), dtype=torch.bool)


def _ensure_nonempty_mask(mask_np: np.ndarray, fs_obs: np.ndarray, n_features: int) -> np.ndarray:
    if mask_np.any():
        return mask_np
    out = mask_np.copy()
    imp = fs_obs[n_features : 2 * n_features]
    out[int(np.argmax(imp))] = 1.0
    return out


# ------------------------------------------------------- Algorithm 1: CTDE MAPPO
class MAPPOTrainer:
    """CTDE Multi-Agent PPO: decentralized actors + centralized value function."""

    algorithm_name = "mappo"

    def __init__(self, env: Any, cfg: MARLConfig, mode: str = "joint") -> None:
        self.env, self.cfg, self.mode = env, cfg, mode
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)

        self.fs = FeatureSelectionActor()
        self.space = DAActionSpace(Agent2Config(n_clusters=env.K, use_local_critic=False))
        self.da = DAPolicyNetwork(env.da_obs_dim, self.space.n_actions, use_local_critic=False)
        self.critic = _build_centralized_critic(env.state_dim)
        self.valid = _valid_da_mask(env, self.space)

        self.params = list(self.fs.parameters()) + list(self.da.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.fs.parameters()) + list(self.da.parameters()), "lr": cfg.lr},
                {"params": list(self.critic.parameters()), "lr": cfg.critic_lr},
            ]
        )

    def distributions(self, fs: torch.Tensor, da: torch.Tensor):
        f_dist = Bernoulli(logits=self.fs(fs))
        logits, _ = self.da(da)
        d_dist = Categorical(logits=logits.masked_fill(~self.valid, -1e9))
        return f_dist, d_dist

    def fs_keep_probs(self, fs_obs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fs(fs_obs))

    def da_action_probs(self, da_obs: torch.Tensor) -> torch.Tensor:
        logits, _ = self.da(da_obs)
        return torch.softmax(logits.masked_fill(~self.valid, -1e9), dim=-1)

    @torch.no_grad()
    def action(self, obs: dict[str, np.ndarray], deterministic: bool = False):
        fs_t = torch.as_tensor(obs[FS], dtype=torch.float32)
        da_t = torch.as_tensor(obs[DA], dtype=torch.float32)
        f_dist, d_dist = self.distributions(fs_t, da_t)
        mask = (f_dist.probs >= 0.5).float() if deterministic else f_dist.sample()
        aid = d_dist.probs.argmax() if deterministic else d_dist.sample()
        if self.mode == "da_only":
            mask = torch.ones_like(mask)
        if self.mode == "fs_only":
            aid = torch.zeros_like(aid)
        mask_np = _ensure_nonempty_mask(mask.numpy(), obs[FS], self.env.F)
        mask_exec = torch.as_tensor(mask_np, dtype=torch.float32)
        env_act = {
            FS: mask_np.astype(np.int8),
            DA: decode_da(self.space, int(aid.item()), self.env),
        }
        # Normalize MultiBinary log-prob by F so PPO ratios stay well-conditioned on F=92
        lf = float(f_dist.log_prob(mask_exec).mean().item())
        ld = float(d_dist.log_prob(aid).item())
        return env_act, mask_np, int(aid.item()), lf, ld

    def collect(self, update: int):
        rows, logs = [], []
        for ep in range(self.cfg.episodes_per_update):
            ep_seed = self.cfg.seed + update * self.cfg.episodes_per_update + ep
            obs, _ = self.env.reset(seed=ep_seed)
            ep_return = 0.0
            ep_steps = 0
            while self.env.agents:
                state = self.env.state().copy()
                with torch.no_grad():
                    value = float(self.critic(torch.as_tensor(state, dtype=torch.float32)).item())
                actions, mask, aid, lf, ld = self.action(obs)
                nxt, r, term, trunc, info = self.env.step(actions)
                with torch.no_grad():
                    nv = float(self.critic(torch.as_tensor(self.env.state(), dtype=torch.float32)).item())
                done_flag = bool(term[FS] or trunc[FS])
                rows.append((obs[FS], obs[DA], state, mask, aid, lf, ld, r[FS], value, nv, term[FS], done_flag))
                ep_return += float(r[FS])
                ep_steps += 1
                rec = {
                    k: info[FS][k]
                    for k in ("macro_f1", "gmean", "pr_auc", "feature_reduction", "reward", "n_synth", "method", "forced_feature")
                }
                rec.update(
                    algorithm=self.algorithm_name,
                    update=update,
                    episode=ep,
                    t=info[FS]["t"],
                    actual_method=self.env.team_augmenter.actual_method,
                    episode_done=done_flag,
                    episode_return=ep_return if done_flag else np.nan,
                    episode_length=ep_steps if done_flag else np.nan,
                )
                logs.append(rec)
                obs = nxt
        return rows, logs

    def update(self, rows: list[tuple]) -> dict[str, float]:
        fs, da, s, mask, aid, lf, ld, r, v, nv, term, done = map(np.asarray, zip(*rows))
        adv, ret = gae(r, v, nv, term, done, self.cfg.discount, self.cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        fs_t, da_t, s_t, mask_t, lf_t, ld_t, adv_t, ret_t = [
            torch.as_tensor(x, dtype=torch.float32) for x in (fs, da, s, mask, lf, ld, adv, ret)
        ]
        aid_t = torch.as_tensor(aid, dtype=torch.long)

        stats = []
        for _ in range(self.cfg.epochs):
            order = self.rng.permutation(len(rows))
            for start in range(0, len(rows), self.cfg.batch_size):
                idx = order[start : start + self.cfg.batch_size]
                f_dist, d_dist = self.distributions(fs_t[idx], da_t[idx])
                policy_loss = torch.tensor(0.0)
                for active, new_lp, old_lp, ent in [
                    (self.mode != "da_only", f_dist.log_prob(mask_t[idx]).mean(-1), lf_t[idx], f_dist.entropy().mean(-1)),
                    (self.mode != "fs_only", d_dist.log_prob(aid_t[idx]), ld_t[idx], d_dist.entropy()),
                ]:
                    if active:
                        ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                        surr1 = ratio * adv_t[idx]
                        surr2 = ratio.clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip) * adv_t[idx]
                        policy_loss = policy_loss - torch.minimum(surr1, surr2).mean() - self.cfg.entropy * ent.mean()

                v_loss = (self.critic(s_t[idx]).squeeze(-1) - ret_t[idx]).square().mean()
                loss = policy_loss + self.cfg.value_coef * v_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite MAPPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                grad = nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
                self.optimizer.step()
                stats.append((float(loss.detach()), float(v_loss.detach()), float(grad)))
        return dict(zip(("loss", "value_loss", "gradient_norm"), np.mean(stats, axis=0).tolist()))

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm_name,
            "mode": self.mode,
            "fs": self.fs.state_dict(),
            "da": self.da.state_dict(),
            "critic": self.critic.state_dict(),
            "config": vars(self.cfg),
        }

    def load_state_dict(self, ckpt: dict[str, Any]) -> None:
        self.fs.load_state_dict(ckpt["fs"])
        self.da.load_state_dict(ckpt["da"])
        self.critic.load_state_dict(ckpt["critic"])

    def eval_mode(self) -> None:
        self.fs.eval()
        self.da.eval()
        self.critic.eval()


# ------------------------------------------------------- Algorithm 2: CTDE MA-A2C
class MAA2CTrainer(MAPPOTrainer):
    """CTDE Multi-Agent Advantage Actor-Critic (A2C).

    Distinct from MAPPO: performs a single synchronous on-policy Advantage
    Actor-Critic gradient update over each rollout without importance-sampling
    ratios, PPO clipping, or multi-epoch reuse.
    """

    algorithm_name = "maa2c"

    def update(self, rows: list[tuple]) -> dict[str, float]:
        fs, da, s, mask, aid, _lf, _ld, r, v, nv, term, done = map(np.asarray, zip(*rows))
        adv, ret = gae(r, v, nv, term, done, self.cfg.discount, self.cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        fs_t, da_t, s_t, mask_t, adv_t, ret_t = [
            torch.as_tensor(x, dtype=torch.float32) for x in (fs, da, s, mask, adv, ret)
        ]
        aid_t = torch.as_tensor(aid, dtype=torch.long)

        f_dist, d_dist = self.distributions(fs_t, da_t)
        policy_loss = torch.tensor(0.0)
        if self.mode != "da_only":
            lp_f = f_dist.log_prob(mask_t).mean(-1)
            policy_loss = policy_loss - (lp_f * adv_t).mean() - self.cfg.entropy * f_dist.entropy().mean()
        if self.mode != "fs_only":
            lp_d = d_dist.log_prob(aid_t)
            policy_loss = policy_loss - (lp_d * adv_t).mean() - self.cfg.entropy * d_dist.entropy().mean()

        v_loss = (self.critic(s_t).squeeze(-1) - ret_t).square().mean()
        loss = policy_loss + self.cfg.value_coef * v_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite MA-A2C loss")

        self.optimizer.zero_grad()
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        self.optimizer.step()
        return {
            "loss": float(loss.detach()),
            "value_loss": float(v_loss.detach()),
            "gradient_norm": float(grad),
        }


# -------------------------------------------- Algorithm 3: Multi-Agent Branching DQN
class MADQNTrainer:
    """Multi-Agent Branching Double DQN (Off-Policy Value-Based RL).

    Combines:
      - Agent 1: ``BranchingDuelingFSQNet`` handling ``MultiBinary(F)`` actions
        via per-feature binary Q-branches + shared state value.
      - Agent 2: ``DuelingDAQNet`` handling discrete masked DA actions.
      - Experience Replay buffer, Double DQN targets, and soft Polyak updates.
    """

    algorithm_name = "madqn"

    def __init__(self, env: Any, cfg: MARLConfig, mode: str = "joint") -> None:
        self.env, self.cfg, self.mode = env, cfg, mode
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)

        self.space = DAActionSpace(Agent2Config(n_clusters=env.K, use_local_critic=False))
        self.valid = _valid_da_mask(env, self.space)

        self.fs_q = BranchingDuelingFSQNet()
        self.fs_target = BranchingDuelingFSQNet()
        self.fs_target.load_state_dict(self.fs_q.state_dict())

        self.da_q = DuelingDAQNet(env.da_obs_dim, self.space.n_actions)
        self.da_target = DuelingDAQNet(env.da_obs_dim, self.space.n_actions)
        self.da_target.load_state_dict(self.da_q.state_dict())

        self.params = list(self.fs_q.parameters()) + list(self.da_q.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.critic_lr)
        self.replay: deque[tuple] = deque(maxlen=cfg.replay_capacity)
        self.epsilon = cfg.eps_start

    def fs_keep_probs(self, fs_obs: torch.Tensor) -> torch.Tensor:
        """Boltzmann keep probabilities from Q(keep) - Q(prune) for XAI compatibility."""
        return torch.sigmoid(self.fs_q.keep_logits(fs_obs))

    def da_action_probs(self, da_obs: torch.Tensor) -> torch.Tensor:
        """Boltzmann action probabilities over valid DA actions for XAI compatibility."""
        q = self.da_q(da_obs)
        return torch.softmax(q.masked_fill(~self.valid, -1e9), dim=-1)

    @torch.no_grad()
    def action(self, obs: dict[str, np.ndarray], deterministic: bool = False):
        fs_t = torch.as_tensor(obs[FS], dtype=torch.float32)
        da_t = torch.as_tensor(obs[DA], dtype=torch.float32)

        q_fs = self.fs_q(fs_t)  # (F, 2)
        greedy_mask = q_fs.argmax(dim=-1).numpy().astype(np.float32)
        if deterministic:
            mask_np = greedy_mask
        else:
            # Per-feature epsilon-greedy exploration around greedy Q mask
            flip = self.rng.random(self.env.F) < (self.epsilon * 0.35)
            rand_bits = (self.rng.random(self.env.F) < 0.55).astype(np.float32)
            mask_np = np.where(flip, rand_bits, greedy_mask).astype(np.float32)

        q_da = self.da_q(da_t).masked_fill(~self.valid, -1e9)
        valid_ids = np.flatnonzero(self.valid.numpy())
        if deterministic or self.rng.random() >= self.epsilon:
            aid = int(q_da.argmax().item())
        else:
            aid = int(self.rng.choice(valid_ids))

        if self.mode == "da_only":
            mask_np = np.ones(self.env.F, dtype=np.float32)
        if self.mode == "fs_only":
            aid = 0
        mask_np = _ensure_nonempty_mask(mask_np, obs[FS], self.env.F)

        env_act = {
            FS: mask_np.astype(np.int8),
            DA: decode_da(self.space, aid, self.env),
        }
        return env_act, mask_np, aid, 0.0, 0.0

    def collect(self, update: int):
        # Anneal epsilon linearly across training updates
        frac = min(1.0, update / max(1, self.cfg.updates - 1))
        self.epsilon = self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

        rows, logs = [], []
        for ep in range(self.cfg.episodes_per_update):
            ep_seed = self.cfg.seed + update * self.cfg.episodes_per_update + ep
            obs, _ = self.env.reset(seed=ep_seed)
            ep_return = 0.0
            ep_steps = 0
            while self.env.agents:
                actions, mask, aid, _, _ = self.action(obs, deterministic=False)
                nxt, r, term, trunc, info = self.env.step(actions)
                done_flag = bool(term[FS] or trunc[FS])
                transition = (
                    obs[FS].copy(),
                    obs[DA].copy(),
                    mask.copy(),
                    aid,
                    float(r[FS]),
                    nxt[FS].copy(),
                    nxt[DA].copy(),
                    bool(term[FS]),
                )
                rows.append(transition)
                self.replay.append(transition)
                ep_return += float(r[FS])
                ep_steps += 1
                rec = {
                    k: info[FS][k]
                    for k in ("macro_f1", "gmean", "pr_auc", "feature_reduction", "reward", "n_synth", "method", "forced_feature")
                }
                rec.update(
                    algorithm=self.algorithm_name,
                    update=update,
                    episode=ep,
                    t=info[FS]["t"],
                    actual_method=self.env.team_augmenter.actual_method,
                    episode_done=done_flag,
                    episode_return=ep_return if done_flag else np.nan,
                    episode_length=ep_steps if done_flag else np.nan,
                )
                logs.append(rec)
                obs = nxt
        return rows, logs

    def _soft_update(self, online: nn.Module, target: nn.Module) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p_o, p_t in zip(online.parameters(), target.parameters()):
                p_t.data.mul_(1.0 - tau).add_(tau * p_o.data)

    def update(self, rows: list[tuple]) -> dict[str, float]:
        if len(self.replay) < 4:
            return {"loss": 0.0, "value_loss": 0.0, "gradient_norm": 0.0}

        batch_sz = min(self.cfg.dqn_batch_size, len(self.replay))
        stats = []
        buf_list = list(self.replay)
        for _ in range(self.cfg.dqn_updates_per_collect):
            idx = self.rng.choice(len(buf_list), size=batch_sz, replace=False)
            batch = [buf_list[i] for i in idx]
            fs, da, mask, aid, r, nfs, nda, term = map(np.asarray, zip(*batch))

            fs_t = torch.as_tensor(fs, dtype=torch.float32)
            da_t = torch.as_tensor(da, dtype=torch.float32)
            nfs_t = torch.as_tensor(nfs, dtype=torch.float32)
            nda_t = torch.as_tensor(nda, dtype=torch.float32)
            mask_t = torch.as_tensor(mask, dtype=torch.long)  # (B, F) in {0, 1}
            aid_t = torch.as_tensor(aid, dtype=torch.long)    # (B,)
            r_t = torch.as_tensor(r, dtype=torch.float32)     # (B,)
            not_term = torch.as_tensor(1.0 - term.astype(np.float32), dtype=torch.float32)

            loss = torch.tensor(0.0)
            td_losses = []
            if self.mode != "da_only":
                q_all = self.fs_q(fs_t)  # (B, F, 2)
                q_taken = q_all.gather(-1, mask_t.unsqueeze(-1)).squeeze(-1)  # (B, F)
                with torch.no_grad():
                    next_best = self.fs_q(nfs_t).argmax(dim=-1, keepdim=True)  # (B, F, 1)
                    next_q = self.fs_target(nfs_t).gather(-1, next_best).squeeze(-1).mean(dim=-1)  # (B,)
                    target_fs = r_t + self.cfg.discount * not_term * next_q
                fs_loss = F.smooth_l1_loss(q_taken, target_fs.unsqueeze(-1).expand_as(q_taken))
                loss = loss + fs_loss
                td_losses.append(float(fs_loss.detach()))

            if self.mode != "fs_only":
                q_da_all = self.da_q(da_t)
                q_da_taken = q_da_all.gather(-1, aid_t.unsqueeze(-1)).squeeze(-1)
                with torch.no_grad():
                    next_q_online = self.da_q(nda_t).masked_fill(~self.valid, -1e9)
                    next_aid = next_q_online.argmax(dim=-1, keepdim=True)
                    next_q_target = self.da_target(nda_t).gather(-1, next_aid).squeeze(-1)
                    target_da = r_t + self.cfg.discount * not_term * next_q_target
                da_loss = F.smooth_l1_loss(q_da_taken, target_da)
                loss = loss + da_loss
                td_losses.append(float(da_loss.detach()))

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MA-BDQN loss")

            self.optimizer.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
            self.optimizer.step()
            self._soft_update(self.fs_q, self.fs_target)
            self._soft_update(self.da_q, self.da_target)
            stats.append((float(loss.detach()), float(np.mean(td_losses)), float(grad)))

        return dict(zip(("loss", "value_loss", "gradient_norm"), np.mean(stats, axis=0).tolist()))

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm_name,
            "mode": self.mode,
            "fs_q": self.fs_q.state_dict(),
            "fs_target": self.fs_target.state_dict(),
            "da_q": self.da_q.state_dict(),
            "da_target": self.da_target.state_dict(),
            "config": vars(self.cfg),
        }

    def load_state_dict(self, ckpt: dict[str, Any]) -> None:
        self.fs_q.load_state_dict(ckpt["fs_q"])
        self.fs_target.load_state_dict(ckpt["fs_target"])
        self.da_q.load_state_dict(ckpt["da_q"])
        self.da_target.load_state_dict(ckpt["da_target"])

    def eval_mode(self) -> None:
        self.fs_q.eval()
        self.fs_target.eval()
        self.da_q.eval()
        self.da_target.eval()


# -------------------------------------------------------------------- Factory
ALGORITHMS = {
    "mappo": MAPPOTrainer,
    "maa2c": MAA2CTrainer,
    "madqn": MADQNTrainer,
}


def build_trainer(algorithm: str, env: Any, cfg: MARLConfig, mode: str = "joint"):
    key = algorithm.lower().strip()
    if key not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)}")
    cfg.algorithm = key
    return ALGORITHMS[key](env, cfg, mode=mode)


def train_algorithm(
    env: Any,
    algorithm: str,
    cfg: MARLConfig,
    mode: str = "joint",
) -> tuple[Any, list[dict], list[dict], float]:
    """Train a MARL trainer and return ``(trainer, rollout_logs, update_logs, elapsed_sec)``."""
    trainer = build_trainer(algorithm, env, cfg, mode=mode)
    t0 = time.perf_counter()
    traces: list[dict] = []
    updates: list[dict] = []
    for u in range(cfg.updates):
        rollout, logs = trainer.collect(u)
        stats = trainer.update(rollout)
        ep_returns = [r["episode_return"] for r in logs if r["episode_done"]]
        ep_lengths = [r["episode_length"] for r in logs if r["episode_done"]]
        traces.extend(dict(mode=mode, **r) for r in logs)
        updates.append(
            {
                "algorithm": algorithm,
                "mode": mode,
                "update": u,
                "mean_step_reward": float(np.mean([r["reward"] for r in logs])),
                "mean_episode_return": float(np.mean(ep_returns)) if ep_returns else float(np.sum([r["reward"] for r in logs])),
                "mean_episode_length": float(np.mean(ep_lengths)) if ep_lengths else float(len(logs)),
                "mean_macro_f1": float(np.mean([r["macro_f1"] for r in logs])),
                "mean_feature_reduction": float(np.mean([r["feature_reduction"] for r in logs])),
                **stats,
            }
        )
    elapsed = time.perf_counter() - t0
    return trainer, traces, updates, elapsed
