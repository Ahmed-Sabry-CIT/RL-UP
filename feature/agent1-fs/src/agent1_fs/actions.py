"""Binary feature-mask action space for Agent 1 (``pi_FS``).

``fs_agent`` acts with ``MultiBinary(F)``: ``1 = keep``, ``0 = prune``. This
wrapper turns policy logits/probabilities into a *valid* mask before it reaches
``JointFSDAEnv``:

* never empty (the environment repairs an empty mask by forcing the most
  important feature — we mirror that locally so the agent's own logs agree);
* ``min_features`` / ``max_features`` budgets (guards against action-space
  collapse and against pruning past the 30-60 % reduction target);
* ``core_features`` that are locked on (the environment assumes nothing about
  them, so this is purely an agent-side prior).

It also explains action deltas (features switched on/off in a step) for the
state-machine diagram and for training logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@dataclass(frozen=True)
class MaskDelta:
    """Which features an action changed relative to the previous mask."""

    activated: tuple[int, ...]
    pruned: tuple[int, ...]
    n_selected: int
    n_features: int

    @property
    def feature_reduction(self) -> float:
        return 1.0 - self.n_selected / max(self.n_features, 1)

    def as_dict(self) -> dict:
        return {
            "activated": list(self.activated),
            "pruned": list(self.pruned),
            "n_activated": len(self.activated),
            "n_pruned": len(self.pruned),
            "n_selected": self.n_selected,
            "feature_reduction": self.feature_reduction,
        }


class FeatureMaskActionSpace:
    """Constrained ``MultiBinary(F)`` mask space used by ``pi_FS``."""

    def __init__(
        self,
        n_features: int,
        *,
        min_features: int = 1,
        max_features: int | None = None,
        core_features: Sequence[int] | None = None,
        threshold: float = 0.5,
        seed: int = 0,
    ) -> None:
        F = int(n_features)
        if F < 1:
            raise ValueError("n_features must be >= 1")
        cores = tuple(sorted({int(i) for i in (core_features or ())}))
        if any(i < 0 or i >= F for i in cores):
            raise ValueError(f"core_features must lie in [0, {F})")

        lo = max(int(min_features), 1)
        hi = F if max_features is None else min(int(max_features), F)
        if lo > hi:
            raise ValueError(f"min_features ({lo}) must be <= max_features ({hi})")
        if len(cores) > hi:
            raise ValueError("core_features exceed max_features")

        self.n_features = F
        self.min_features = max(lo, len(cores))
        self.max_features = hi
        self.core_features = cores
        self.threshold = float(threshold)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------- helpers
    @property
    def dim(self) -> int:
        return self.n_features

    def as_gym_space(self):
        """The matching Gymnasium/PettingZoo ``MultiBinary`` space, if installed."""
        try:
            import gymnasium as gym

            return gym.spaces.MultiBinary(self.n_features)
        except Exception:  # pragma: no cover - optional dependency
            return None

    def contains(self, action: Sequence[int] | np.ndarray) -> bool:
        try:
            arr = np.asarray(action)
        except Exception:  # pragma: no cover - defensive
            return False
        if arr.shape != (self.n_features,):
            return False
        if not np.isin(arr, [0, 1]).all():
            return False
        if self.core_features and not all(int(arr[i]) == 1 for i in self.core_features):
            return False
        n = int(arr.sum())
        return self.min_features <= n <= self.max_features

    def _apply_cores(self, mask: np.ndarray) -> np.ndarray:
        if self.core_features:
            mask = mask.copy()
            mask[list(self.core_features)] = True
        return mask

    def _enforce_budget(self, mask: np.ndarray, scores: np.ndarray | None) -> np.ndarray:
        """Add/drop features until ``min_features <= mask.sum() <= max_features``."""
        mask = np.asarray(mask, dtype=bool)
        F = self.n_features
        if scores is None:
            # deterministic, index-ordered fallback
            rank = np.arange(F)
        else:
            s = np.nan_to_num(np.asarray(scores, dtype=np.float64).reshape(-1),
                              nan=0.0, posinf=0.0, neginf=0.0)
            if s.size != F:
                raise ValueError(f"scores length {s.size} != n_features {F}")
            rank = np.argsort(-s, kind="stable")

        core_set = set(self.core_features)
        selected: list[int] = list(self.core_features)
        for i in rank:
            idx = int(i)
            if len(selected) >= self.max_features:
                break
            if mask[idx] and idx not in core_set:
                selected.append(idx)
        if len(selected) < self.min_features:
            selected_set = set(selected)
            for i in rank:
                idx = int(i)
                if len(selected) >= self.min_features:
                    break
                if idx not in selected_set:
                    selected.append(idx)
                    selected_set.add(idx)
        out = np.zeros(F, dtype=bool)
        out[selected] = True
        return out

    # -------------------------------------------------------------- policy
    def repair(self, mask: Sequence[int] | np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        """Project any mask into the valid set (non-empty, within budget, cores on)."""
        arr = np.asarray(mask, dtype=bool).reshape(-1)
        if arr.size != self.n_features:
            raise ValueError(f"mask length {arr.size} != n_features {self.n_features}")
        return self._enforce_budget(arr, scores)

    def from_probs(
        self,
        probs: np.ndarray,
        *,
        threshold: float | None = None,
        scores: np.ndarray | None = None,
    ) -> np.ndarray:
        """Binarise keep-probabilities (``p >= threshold``), then enforce the budget."""
        p = np.nan_to_num(np.asarray(probs, dtype=np.float64).reshape(-1),
                          nan=0.0, posinf=1.0, neginf=0.0)
        if p.size != self.n_features:
            raise ValueError(f"probs length {p.size} != n_features {self.n_features}")
        if p.min() < -1e-9 or p.max() > 1.0 + 1e-9:
            raise ValueError("probs must lie in [0, 1]")
        tau = self.threshold if threshold is None else float(threshold)
        mask = p >= tau
        return self._enforce_budget(mask, p if scores is None else scores)

    def from_logits(
        self,
        logits: np.ndarray,
        *,
        threshold: float | None = None,
        scores: np.ndarray | None = None,
    ) -> np.ndarray:
        """Binarise raw actor logits via a sigmoid keep-probability."""
        z = np.asarray(logits, dtype=np.float64).reshape(-1)
        if z.size != self.n_features:
            raise ValueError(f"logits length {z.size} != n_features {self.n_features}")
        return self.from_probs(_sigmoid(z), threshold=threshold, scores=scores)

    def top_k(self, scores: np.ndarray, k: int | None = None) -> np.ndarray:
        """Deterministic mask keeping the ``k`` highest-scoring features."""
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        if s.size != self.n_features:
            raise ValueError(f"scores length {s.size} != n_features {self.n_features}")
        kk = int(k) if k is not None else int(round(0.6 * self.n_features))
        kk = max(self.min_features, min(self.max_features, kk))
        core_set = set(self.core_features)
        selected: list[int] = list(self.core_features)
        for i in np.argsort(-s, kind="stable"):
            if len(selected) >= kk:
                break
            idx = int(i)
            if idx not in core_set:
                selected.append(idx)
        mask = np.zeros(self.n_features, dtype=bool)
        mask[selected] = True
        return mask

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Random valid mask (used by the environment's space and by tests)."""
        gen = self.rng if rng is None else rng
        mask = gen.random(self.n_features) < 0.5
        return self._enforce_budget(mask, None)

    def sample_near(
        self,
        mask: Sequence[int] | np.ndarray,
        *,
        flip_prob: float = 0.1,
        rng: np.random.Generator | None = None,
        scores: np.ndarray | None = None,
    ) -> np.ndarray:
        """Neighbouring mask: flip each bit with ``flip_prob`` (temporal exploration)."""
        base = np.asarray(mask, dtype=bool).reshape(-1)
        if base.size != self.n_features:
            raise ValueError(f"mask length {base.size} != n_features {self.n_features}")
        gen = self.rng if rng is None else rng
        flips = gen.random(self.n_features) < float(np.clip(flip_prob, 0.0, 1.0))
        return self._enforce_budget(base ^ flips, scores)

    # ------------------------------------------------------------ reporting
    def describe(self, mask: Sequence[int] | np.ndarray) -> MaskDelta:
        """Selected/active counts for a mask (no previous state)."""
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.size != self.n_features:
            raise ValueError(f"mask length {m.size} != n_features {self.n_features}")
        return MaskDelta(activated=tuple(int(i) for i in np.flatnonzero(m)),
                        pruned=tuple(int(i) for i in np.flatnonzero(~m)),
                        n_selected=int(m.sum()), n_features=self.n_features)

    def delta(self, previous: Sequence[int] | np.ndarray, current: Sequence[int] | np.ndarray) -> MaskDelta:
        """State-machine transition between two masks (activated / pruned)."""
        prev = np.asarray(previous, dtype=bool).reshape(-1)
        cur = np.asarray(current, dtype=bool).reshape(-1)
        if prev.size != self.n_features or cur.size != self.n_features:
            raise ValueError("both masks must have n_features entries")
        on = np.flatnonzero(~prev & cur)
        off = np.flatnonzero(prev & ~cur)
        return MaskDelta(activated=tuple(int(i) for i in on),
                        pruned=tuple(int(i) for i in off),
                        n_selected=int(cur.sum()), n_features=self.n_features)

    def names(self, mask: Sequence[int] | np.ndarray, feature_names: Iterable[str]) -> list[str]:
        """Active feature names in projected column order."""
        names = list(feature_names)
        if len(names) != self.n_features:
            raise ValueError(f"feature_names length ({len(names)}) != n_features {self.n_features}")
        m = np.asarray(mask, dtype=bool).reshape(-1)
        return [names[i] for i in np.flatnonzero(m)]
