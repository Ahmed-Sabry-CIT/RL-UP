"""Agent 1 — ``pi_FS`` policy networks (PyTorch actor + deterministic baseline).

Architecture (see ``docs/diagrams.md`` §2 and §4)::

    per-feature encoder  [mask_f, importance_f, redundancy_f] -> d     (3 -> h -> d)
    global context       [t/T, F1, G-Mean, selected-fraction] -> d     (4 -> d)
    shared trunk         ReLU(Linear(d -> d)) on (embedding + context)
    action head          Linear(d -> 1) per feature -> logits (F)
    structured bias      + softplus(g_imp) * F * (importance - mean)
                         - softplus(g_red) * (redundancy - mean)
    mask                 MultiBinary(F), p_f = sigmoid(logit_f)

The encoder is *feature-wise*, so the same actor handles any ``F`` and shares
statistics across features — the redundancy/SHAP priors enter both as encoded
inputs and as an additive structured bias, which is what stops the mask head
from re-selecting a feature that duplicates one already kept.

A dependency-free ``HeuristicFeaturePolicy`` is included so the component, its
tests and the demo script still run where PyTorch is unavailable; the CTDE PPO
lead only needs ``FeatureSelectionActor``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .state import FS_OBS_SCALAR_DIM, n_features_from_observation

try:  # PyTorch is optional at import time, required for the learned actor
    import torch
    from torch import nn
    from torch.distributions import Bernoulli

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised on machines without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    Bernoulli = None  # type: ignore
    TORCH_AVAILABLE = False


def _as_float_array(obs: Any) -> np.ndarray:
    arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    n_features_from_observation(arr)  # validates 3F+4
    return arr


@dataclass(frozen=True)
class PolicyStep:
    """A sampled mask plus the quantities PPO needs for its ratio/entropy terms."""

    mask: np.ndarray
    log_prob: float
    entropy: float
    value: float = 0.0


if TORCH_AVAILABLE:

    def _as_detached_tensor(value: Any, *, dtype: Any, device: Any) -> Any:
        if torch.is_tensor(value):
            return value.detach().to(device=device, dtype=dtype)
        return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)

    class FeatureSelectionActor(nn.Module):
        """``pi_FS`` actor: ``fs_obs (3F+4) -> Bernoulli logits over F features``."""

        def __init__(
            self,
            *,
            hidden: int = 64,
            feature_dim: int = 32,
            dropout: float = 0.0,
            init_importance_gain: float = 0.5,
            init_redundancy_gain: float = 0.5,
        ) -> None:
            super().__init__()
            if hidden < 4 or feature_dim < 2:
                raise ValueError("hidden >= 4 and feature_dim >= 2 are required")

            self.hidden = int(hidden)
            self.feature_dim = int(feature_dim)

            self.feature_encoder = nn.Sequential(
                nn.Linear(3, hidden),
                nn.ReLU(),
                nn.Linear(hidden, feature_dim),
                nn.ReLU(),
            )
            self.context_encoder = nn.Sequential(
                nn.Linear(FS_OBS_SCALAR_DIM, feature_dim),
                nn.ReLU(),
            )
            self.trunk = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )
            self.action_head = nn.Linear(feature_dim, 1)
            # Start near a 60 % keep-rate (the project's 30-60 % reduction target)
            # instead of "keep everything"; learning moves it from there.
            nn.init.constant_(self.action_head.bias, math.log(0.6 / 0.4))

            # Structured priors: raw parameters -> softplus keeps gains >= 0
            self.importance_gain = nn.Parameter(
                torch.tensor(float(np.log(np.expm1(init_importance_gain))), dtype=torch.float32)
            )
            self.redundancy_gain = nn.Parameter(
                torch.tensor(float(np.log(np.expm1(init_redundancy_gain))), dtype=torch.float32)
            )

        # ------------------------------------------------------------ core
        def forward(self, obs: Any) -> Any:
            """Return logits ``(F,)`` for one observation or ``(B, F)`` for a batch."""
            x = obs if torch.is_tensor(obs) else torch.as_tensor(np.asarray(obs), dtype=torch.float32)
            x = x.to(self.action_head.weight.dtype)
            if x.dim() == 1:
                x = x.unsqueeze(0)
                squeeze = True
            elif x.dim() == 2:
                squeeze = False
            else:
                raise ValueError(f"obs must be 1-D or 2-D, got shape {tuple(x.shape)}")

            n_features = n_features_from_observation(x[0].detach().cpu().numpy())
            if x.shape[-1] != 3 * n_features + FS_OBS_SCALAR_DIM:
                raise ValueError("observation width does not match 3F+4")

            features = x[:, : 3 * n_features].reshape(x.shape[0], 3, n_features).transpose(1, 2)
            scalars = x[:, 3 * n_features:]
            importance = features[..., 1]
            redundancy = features[..., 2]

            context = self.context_encoder(scalars).unsqueeze(1)      # (B, 1, d)
            emb = self.feature_encoder(features) + context            # (B, F, d)
            shared = self.trunk(emb)                                  # (B, F, d)
            logits = self.action_head(shared).squeeze(-1)             # (B, F)

            # Centre both priors so they reorder features without shifting the
            # overall keep-rate (a global shift would be indistinguishable from
            # the head bias and would collapse the mask to all-ones).
            g_imp = nn.functional.softplus(self.importance_gain)
            g_red = nn.functional.softplus(self.redundancy_gain)
            imp_c = importance - importance.mean(dim=-1, keepdim=True)
            red_c = redundancy - redundancy.mean(dim=-1, keepdim=True)
            logits = logits + g_imp * (imp_c * n_features) - g_red * red_c
            return logits.squeeze(0) if squeeze else logits

        def distribution(self, obs: Any) -> Any:
            return Bernoulli(logits=self.forward(obs))

        # ------------------------------------------------------------ acting
        def act(
            self,
            obs: Any,
            space: Any,
            *,
            explore: bool = True,
            rng: np.random.Generator | None = None,
        ) -> np.ndarray:
            """Sample (or threshold) a mask, then project it into the valid set."""
            obs_arr = _as_float_array(obs)
            with torch.no_grad():
                logits = self.forward(obs_arr).detach().cpu().numpy()
            if not explore:
                return space.from_logits(logits)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
            gen = rng
            if gen is None:
                gen = np.random.default_rng()
            sampled = (gen.random(probs.size) < probs).astype(bool)
            return space.repair(sampled, scores=obs_arr[probs.size:2 * probs.size])

        def step(
            self,
            obs: Any,
            space: Any,
            *,
            explore: bool = True,
            rng: np.random.Generator | None = None,
        ) -> PolicyStep:
            """Like :meth:`act`, but also returns the log-prob/entropy of the mask."""
            obs_arr = _as_float_array(obs)
            with torch.no_grad():
                logits = self.forward(obs_arr)
                dist = Bernoulli(logits=logits)
                logits_np = logits.detach().cpu().numpy()
                if explore:
                    if rng is not None:
                        probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))
                        raw_mask = (rng.random(probs.size) < probs).astype(bool)
                    else:
                        raw_mask = dist.sample().cpu().numpy().astype(bool)
                    mask = space.repair(
                        raw_mask,
                        scores=obs_arr[logits.numel():2 * logits.numel()],
                    )
                else:
                    mask = space.from_logits(logits_np)
                executed = torch.as_tensor(
                    mask.astype(np.float32),
                    dtype=logits.dtype,
                    device=logits.device,
                )
                log_prob = float(dist.log_prob(executed).sum().item())
                entropy = float(dist.entropy().sum().item())
            return PolicyStep(mask=mask, log_prob=log_prob, entropy=entropy)

        def evaluate_actions(self, obs: Any, masks: Any) -> dict:
            """PPO helper: per-sample ``log_prob``/``entropy`` for taken masks."""
            logits = self.forward(obs)
            m = (
                masks.to(device=logits.device, dtype=logits.dtype)
                if torch.is_tensor(masks)
                else torch.as_tensor(np.asarray(masks), dtype=logits.dtype, device=logits.device)
            )
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            if m.dim() == 1:
                m = m.unsqueeze(0)
            dist = Bernoulli(logits=logits)
            log_prob = dist.log_prob(m).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return {"log_prob": log_prob, "entropy": entropy, "logits": logits}

        def ppo_loss(
            self,
            obs: Any,
            masks: Any,
            old_log_prob: Any,
            advantages: Any,
            *,
            clip: float = 0.2,
            entropy_coef: float = 0.01,
            value: Any = None,
            returns: Any = None,
            value_coef: float = 0.5,
        ) -> tuple[Any, dict]:
            """Clipped-surrogate policy loss for the CTDE PPO integration.

            ``advantages``/``old_log_prob`` are treated as constants (detached).
            An optional value head is not part of ``pi_FS`` — the centralised
            critic belongs to the MARL lead — so ``value``/``returns`` are only
            scored when both are supplied.
            """
            out = self.evaluate_actions(obs, masks)
            log_prob = out["log_prob"]
            entropy = out["entropy"].mean()
            adv = _as_detached_tensor(
                advantages, dtype=log_prob.dtype, device=log_prob.device
            ).reshape(-1)
            old = _as_detached_tensor(
                old_log_prob, dtype=log_prob.dtype, device=log_prob.device
            ).reshape(-1)
            if adv.numel() != log_prob.numel():
                raise ValueError("advantages and masks must share the sample dimension")
            ratio = torch.exp(log_prob - old)
            surrogate = torch.minimum(ratio * adv,
                                      torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv)
            loss = -surrogate.mean() - entropy_coef * entropy
            stats = {
                "policy_loss": float(loss.item()),
                "entropy": float(entropy.item()),
                "approx_kl": float((old - log_prob).mean().item()),
                "clip_fraction": float(((ratio - 1.0).abs() > clip).float().mean().item()),
            }
            if value is not None and returns is not None:
                v = _as_detached_tensor(
                    value, dtype=log_prob.dtype, device=log_prob.device
                ).reshape(-1)
                r = _as_detached_tensor(
                    returns, dtype=log_prob.dtype, device=log_prob.device
                ).reshape(-1)
                v_loss = nn.functional.mse_loss(v, r)
                loss = loss + value_coef * v_loss
                stats["value_loss"] = float(v_loss.item())
            return loss, stats
else:  # pragma: no cover - PyTorch unavailable
    FeatureSelectionActor = None  # type: ignore[assignment,misc]


class HeuristicFeaturePolicy:
    """Deterministic, dependency-free ``pi_FS`` baseline.

    Keeps the ``keep_fraction`` features with the best
    ``importance - redundancy_weight * redundancy`` score. This is the reference
    the learned actor must beat, and it makes the component runnable offline.
    """

    def __init__(
        self,
        *,
        keep_fraction: float = 0.6,
        redundancy_weight: float = 1.0,
        temperature: float = 10.0,
    ) -> None:
        if not 0.0 < keep_fraction <= 1.0:
            raise ValueError("keep_fraction must be in (0, 1]")
        self.keep_fraction = float(keep_fraction)
        self.redundancy_weight = float(redundancy_weight)
        self.temperature = float(temperature)

    def scores(self, obs: Any) -> np.ndarray:
        arr = _as_float_array(obs)
        F = n_features_from_observation(arr)
        importance = arr[F:2 * F] * F          # back to a comparable scale
        redundancy = arr[2 * F:3 * F]
        return importance - self.redundancy_weight * redundancy

    def logits(self, obs: Any) -> np.ndarray:
        s = self.scores(obs)
        centre = float(np.median(s))
        return self.temperature * (s - centre)

    def act(
        self,
        obs: Any,
        space: Any,
        *,
        explore: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        scores = self.scores(obs)
        k = max(space.min_features, int(round(self.keep_fraction * space.n_features)))
        k = min(k, space.max_features)
        if not explore:
            return space.top_k(scores, k)
        gen = rng if rng is not None else space.rng
        return space.sample_near(space.top_k(scores, k), flip_prob=0.1, rng=gen, scores=scores)

    def step(self, obs: Any, space: Any, *, explore: bool = False,
             rng: np.random.Generator | None = None) -> PolicyStep:
        mask = self.act(obs, space, explore=explore, rng=rng)
        return PolicyStep(mask=mask, log_prob=0.0, entropy=0.0)


def build_policy(kind: str = "auto", *, seed: int | None = None, **kwargs: Any):
    """Factory used by the scripts: ``"auto" | "torch" | "heuristic"``.

    ``seed`` seeds PyTorch before the actor is constructed, so weight
    initialisation (and therefore any reported mask) is reproducible.
    """
    if kind in {"auto", "torch"}:
        if TORCH_AVAILABLE:
            if seed is not None:
                torch.manual_seed(int(seed))
            return FeatureSelectionActor(**kwargs)
        if kind == "torch":
            raise ImportError("PyTorch is not installed; install torch to use pi_FS actor")
    return HeuristicFeaturePolicy(**{k: v for k, v in kwargs.items()
                                     if k in {"keep_fraction", "redundancy_weight", "temperature"}})
