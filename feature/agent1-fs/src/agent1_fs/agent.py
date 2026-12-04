"""``FeatureSelectionAgent`` — binds the ``pi_FS`` policy to ``JointFSDAEnv``.

The agent is the only place that knows about the environment's action dict, so
the policy stays testable in isolation::

    agent = FeatureSelectionAgent(policy, n_features=env.F)
    obs, _ = env.reset(seed=0)
    mask = agent.act(obs["fs_agent"])
    env.step({"fs_agent": mask, "da_agent": {"method": 1, ...}})
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .actions import FeatureMaskActionSpace, MaskDelta
from .state import FeatureObservationBuilder, n_features_from_observation
from .subspace import SubspaceProjection

FS_AGENT = "fs_agent"


def default_da_action(cluster: int = 0, method: int = 1, ratio: float = 0.5) -> dict:
    """Placeholder ``pi_DA`` action so ``pi_FS`` can be rolled out alone.

    ``method=1`` is SMOTE and ``ratio=0.5`` closes half of the imbalance gap;
    the real Agent 2 policy replaces this in integrated runs.
    """
    return {
        "method": int(method),
        "ratio": np.array([float(ratio)], dtype=np.float32),
        "cluster": int(cluster),
    }


@dataclass
class StepRecord:
    """One logged ``pi_FS`` step (state-machine transitions + metrics)."""

    t: int
    n_selected: int
    feature_reduction: float
    macro_f1: float
    gmean: float
    pr_auc: float
    reward: float
    delta: MaskDelta | None = None
    mask: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, bool))

    def as_dict(self) -> dict:
        return {
            "t": self.t,
            "n_selected": self.n_selected,
            "feature_reduction": self.feature_reduction,
            "macro_f1": self.macro_f1,
            "gmean": self.gmean,
            "pr_auc": self.pr_auc,
            "reward": self.reward,
            **(self.delta.as_dict() if self.delta is not None else {}),
        }


class FeatureSelectionAgent:
    """Owner of the ``pi_FS`` mask: observation -> constrained action."""

    def __init__(
        self,
        policy: Any,
        n_features: int,
        *,
        min_features: int = 1,
        max_features: int | None = None,
        core_features: list[int] | None = None,
        feature_names: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        F = int(n_features)
        if F < 1:
            raise ValueError("n_features must be >= 1")
        if feature_names is not None:
            names_tuple = tuple(feature_names)
            if len(names_tuple) != F:
                raise ValueError(
                    f"feature_names length ({len(names_tuple)}) != n_features ({F})"
                )
        else:
            names_tuple = None
        self.n_features = F
        self.policy = policy
        self.feature_names = names_tuple
        self._seed = int(seed)
        self.space = FeatureMaskActionSpace(
            F, min_features=min_features, max_features=max_features,
            core_features=core_features, seed=self._seed,
        )
        self.rng = np.random.default_rng(self._seed)
        self.mask = np.ones(F, dtype=bool)
        self.t = 0

    # ------------------------------------------------------------- helpers
    @property
    def projection(self) -> SubspaceProjection:
        return SubspaceProjection(self.mask, feature_names=self.feature_names)

    def builder(self, redundancy: np.ndarray) -> FeatureObservationBuilder:
        """Observation builder matching the environment's frozen layout."""
        return FeatureObservationBuilder(redundancy)

    def check_observation(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        F = n_features_from_observation(arr)
        if F != self.n_features:
            raise ValueError(
                f"observation implies F={F}, agent was built for F={self.n_features}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("observation contains NaN/Inf")
        return arr

    # ------------------------------------------------------------ decision
    def act(self, obs: np.ndarray, *, explore: bool = True) -> np.ndarray:
        """Return a valid ``MultiBinary(F)`` mask for the current observation."""
        arr = self.check_observation(obs)
        if hasattr(self.policy, "act"):
            mask = self.policy.act(arr, self.space, explore=explore, rng=self.rng)
        elif hasattr(self.policy, "logits"):
            mask = self.space.from_logits(self.policy.logits(arr))
        else:  # pragma: no cover - defensive
            raise TypeError("policy must expose act(obs, space, ...) or logits(obs)")
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.size != self.n_features:
            raise ValueError(
                f"policy produced mask of length {mask.size}, expected {self.n_features}"
            )
        if not mask.any():
            mask = self.space.repair(mask, scores=arr[self.n_features:2 * self.n_features])
        return mask

    def env_action(
        self,
        obs: np.ndarray,
        *,
        explore: bool = True,
        da_action: Mapping[str, Any] | None = None,
    ) -> dict:
        """A complete action dict for ``JointFSDAEnv.step``."""
        mask = self.act(obs, explore=explore)
        return {
            FS_AGENT: mask.astype(np.int8),
            "da_agent": dict(da_action) if da_action is not None else default_da_action(),
        }

    # ----------------------------------------------------------- lifecycle
    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self.mask = np.ones(self.n_features, dtype=bool)
        self.t = 0
        self.rng = np.random.default_rng(self._seed)

    def observe(
        self,
        obs: np.ndarray,
        *,
        mask: np.ndarray,
        info: Mapping[str, Any],
    ) -> StepRecord:
        """Record the transition produced by the environment after acting."""
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.size != self.n_features:
            raise ValueError(f"mask length {m.size} != n_features {self.n_features}")
        delta = self.space.delta(self.mask, m) if self.t > 0 or self.mask is not None else None
        self.mask = m
        self.t += 1
        rec = StepRecord(
            t=int(info.get("t", self.t)),
            n_selected=int(m.sum()),
            feature_reduction=1.0 - float(m.sum()) / self.n_features,
            macro_f1=float(info.get("macro_f1", 0.0)),
            gmean=float(info.get("gmean", 0.0)),
            pr_auc=float(info.get("pr_auc", 0.0)),
            reward=float(info.get("reward", 0.0)),
            delta=delta,
            mask=m.copy(),
        )
        return rec


def run_episode(
    env: Any,
    agent: FeatureSelectionAgent,
    *,
    seed: int | None = None,
    explore: bool = True,
    da_action: Mapping[str, Any] | None = None,
    max_steps: int | None = None,
) -> dict:
    """Roll ``pi_FS`` through one episode and return a serialisable trace."""
    obs, infos = env.reset(seed=seed)
    agent.reset(seed=seed)
    trace: list[dict] = []
    done_reason = "max_steps"
    while env.agents:
        current = obs[FS_AGENT]
        mask = agent.act(current, explore=explore)
        actions = {FS_AGENT: mask.astype(np.int8),
                   "da_agent": dict(da_action) if da_action is not None else default_da_action()}
        obs, rewards, terminated, truncated, infos = env.step(actions)
        info = infos.get(FS_AGENT, {})
        trace.append(agent.observe(obs[FS_AGENT], mask=mask, info=info).as_dict())
        if (max_steps is not None and len(trace) >= max_steps) or not env.agents:
            done_reason = ("max_steps" if max_steps is not None and len(trace) >= max_steps
                           else "terminated" if terminated.get(FS_AGENT) else "truncated")
            break
    final = trace[-1] if trace else {}
    return {
        "steps": len(trace),
        "done_reason": done_reason,
        "trace": trace,
        "final_mask": agent.mask.astype(int).tolist(),
        "n_selected": int(agent.mask.sum()),
        "feature_reduction": 1.0 - float(agent.mask.sum()) / agent.n_features,
        "macro_f1": final.get("macro_f1"),
        "gmean": final.get("gmean"),
        "pr_auc": final.get("pr_auc"),
    }
