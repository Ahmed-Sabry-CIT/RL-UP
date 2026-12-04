"""Single-agent REINFORCE warm-start for ``pi_FS``.

This is deliberately *not* the CTDE PPO trainer (that belongs to the MARL lead).
It exists so Agent 1's actor can be exercised end-to-end against the frozen
environment — every step re-trains the downstream classifier, so the reward is
the real shared objective rather than a proxy. The checkpoint and the greedy
mask it produces are what the integration branch consumes.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .agent import FS_AGENT, default_da_action
from .policy import TORCH_AVAILABLE, FeatureSelectionActor

if TORCH_AVAILABLE:  # pragma: no cover - import guard
    import torch
    from torch.distributions import Bernoulli


def _discounted(returns: list[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(returns), dtype=np.float32)
    running = 0.0
    for i in range(len(returns) - 1, -1, -1):
        running = returns[i] + gamma * running
        out[i] = running
    return out


def train_reinforce(
    env: Any,
    actor: "FeatureSelectionActor",
    *,
    episodes: int = 20,
    lr: float = 3e-3,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    baseline_decay: float = 0.9,
    seed: int = 0,
    da_action: Mapping[str, Any] | None = None,
    normalize_returns: bool = True,
    space: Any | None = None,
) -> dict:
    """Train ``pi_FS`` for ``episodes`` with a learned baseline.

    Returns ``{"history": [...], "mask": (F,) int, "best_return": float}``.
    The mask is the greedy (``p >= 0.5``) policy evaluated after training.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for train_reinforce")
    if episodes < 1:
        raise ValueError("episodes must be >= 1")

    torch.manual_seed(int(seed))          # sampled masks must be reproducible
    np.random.seed(int(seed))
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    space = space if space is not None else _space_for(env)
    baseline = 0.0
    history: list[dict] = []
    best = {"return": -np.inf, "mask": None}
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        log_probs, entropies, rewards, masks = [], [], [], []
        while env.agents:
            arr = np.asarray(obs[FS_AGENT], dtype=np.float32)
            n_features = (arr.size - 4) // 3
            x = torch.as_tensor(arr).unsqueeze(0)
            dist = Bernoulli(logits=actor(x))
            sampled = dist.sample()
            # Project into the valid set (budget floor/ceiling, non-empty) and score
            # the mask that is actually executed, so the PPO/REINFORCE ratio stays
            # consistent with the environment's action.
            mask = space.repair(sampled.squeeze(0).numpy().astype(bool),
                                scores=arr[n_features: 2 * n_features])
            executed = torch.as_tensor(mask.astype(np.float32)).unsqueeze(0)
            log_probs.append(dist.log_prob(executed).sum())
            entropies.append(dist.entropy().sum())
            masks.append(mask)
            actions = {
                FS_AGENT: mask.astype(np.int8),
                "da_agent": dict(da_action) if da_action is not None else default_da_action(),
            }
            obs, reward, _, _, info = env.step(actions)
            rewards.append(float(reward[FS_AGENT]))

        returns = _discounted(rewards, gamma)
        baseline = baseline_decay * baseline + (1.0 - baseline_decay) * float(returns.mean())
        advantages = returns - baseline
        if normalize_returns and advantages.size > 1 and advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        adv_t = torch.as_tensor(advantages, dtype=torch.float32)
        lp = torch.stack(log_probs)
        ent = torch.stack(entropies)
        loss = -(lp * adv_t.detach()).mean() - entropy_coef * ent.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()

        episode_return = float(np.sum(rewards))
        history.append({
            "episode": ep + 1,
            "steps": len(rewards),
            "return": episode_return,
            "mean_reward": float(np.mean(rewards)),
            "final_f1": float(info[FS_AGENT]["macro_f1"]),
            "final_feature_reduction": float(info[FS_AGENT]["feature_reduction"]),
            "policy_loss": float(loss.item()),
            "entropy": float(ent.mean().item()),
        })
        if episode_return > best["return"]:
            best = {"return": episode_return, "mask": masks[-1].copy()}

    greedy = greedy_mask(env, actor, space=space, seed=seed + 1000)
    return {"history": history, "mask": greedy, "best_return": float(best["return"])}


def greedy_mask(
    env: Any,
    actor: "FeatureSelectionActor",
    *,
    space: Any | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Evaluate the deterministic (thresholded) policy on one reset observation."""
    obs, _ = env.reset(seed=seed)
    arr = np.asarray(obs[FS_AGENT], dtype=np.float32)
    n_features = (arr.size - 4) // 3
    with torch.no_grad():
        logits = actor(torch.as_tensor(arr).unsqueeze(0)).squeeze(0).numpy()
    space = space if space is not None else _space_for(env)
    m = space.repair(logits > 0.0, scores=arr[n_features: 2 * n_features])
    return m.astype(bool)


def _space_for(env: Any) -> Any:
    from .actions import FeatureMaskActionSpace

    return getattr(env, "_agent1_space", None) or FeatureMaskActionSpace(env.F)
