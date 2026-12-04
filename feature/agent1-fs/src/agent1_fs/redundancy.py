"""Correlation-based feature redundancy analysis for Agent 1 (``pi_FS``).

The frozen environment contract (``docs/INTERFACE_CONTRACT.md``) gives every
``pi_FS`` observation a redundancy block defined as the row-mean of the absolute
Pearson correlation matrix with the diagonal zeroed::

    redundancy_f = sum_{g != f} |corr(f, g)| / max(F - 1, 1)

This module computes exactly that vector (bit-compatible with
``JointFSDAEnv.redundancy``), plus the full pairwise matrix and the redundancy
*groups* used by the pruning diagram: features joined by ``|corr| >= tau``.

Reference: Shehab Hossam El-Din Helmy Mohamed — Days 4-5, "compute feature
correlation redundancy matrices and wire global SHAP importance vectors into
state observations".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

REDUNDANCY_METRIC = "mean_abs_pearson_with_other_features"


def safe_correlation_matrix(X: np.ndarray, *, min_std: float = 1e-12) -> np.ndarray:
    """Return the absolute Pearson correlation matrix with a zero diagonal.

    Constant columns (``std < min_std``) are treated as uncorrelated instead of
    propagating ``NaN``, matching the environment's ``nan_to_num`` behaviour.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {arr.shape}")
    if arr.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if not np.isfinite(arr).all():
        raise ValueError("X contains NaN/Inf; impute and scale upstream")

    n, F = arr.shape
    if n < 3:
        raise ValueError("need at least 3 rows to estimate correlations")

    std = arr.std(axis=0)
    centred = arr.copy()
    degenerate = std < min_std
    if degenerate.any():
        centred[:, degenerate] = 0.0
    z = centred - centred.mean(axis=0)
    gram = z.T @ z
    d = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    denom = np.outer(d, d)
    denom[denom < min_std] = 1.0          # constant columns -> zero correlation
    corr = np.nan_to_num(gram / denom, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    return np.abs(corr)


def redundancy_scores(corr: np.ndarray) -> np.ndarray:
    """Row-mean redundancy in ``[0, 1]`` (the environment's ``redundancy`` block)."""
    mat = np.asarray(corr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"correlation matrix must be square, got {mat.shape}")
    F = mat.shape[0]
    if not np.isfinite(mat).all():
        raise ValueError("correlation matrix contains NaN/Inf")
    return (mat.sum(axis=1) / max(F - 1, 1)).astype(np.float32)


def redundancy_groups(corr: np.ndarray, threshold: float = 0.9) -> list[list[int]]:
    """Group feature indices connected by ``|corr| >= threshold`` (union-find).

    Returns one sorted list per group with at least two members, sorted by
    descending group size so the most redundant cluster comes first.
    """
    mat = np.asarray(corr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"correlation matrix must be square, got {mat.shape}")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    F = mat.shape[0]
    parent = list(range(F))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(F):
        for j in range(i + 1, F):
            if mat[i, j] >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    buckets: dict[int, list[int]] = {}
    for i in range(F):
        buckets.setdefault(find(i), []).append(i)
    groups = [sorted(g) for g in buckets.values() if len(g) > 1]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


@dataclass
class RedundancyAnalyzer:
    """Fitted redundancy view of one training split for ``pi_FS``.

    ``fit`` is the only stateful step; everything else is a pure query, so the
    same analysis can be reused across every episode step (the matrix is static,
    exactly like the environment's precomputed redundancy block).
    """

    threshold: float = 0.9
    feature_names: Sequence[str] | None = None
    corr_: np.ndarray | None = field(default=None, repr=False)
    scores_: np.ndarray | None = field(default=None, repr=False)
    groups_: list[list[int]] = field(default_factory=list, repr=False)

    def fit(self, X: np.ndarray) -> "RedundancyAnalyzer":
        self.corr_ = safe_correlation_matrix(X)
        self.scores_ = redundancy_scores(self.corr_)
        self.groups_ = redundancy_groups(self.corr_, self.threshold)
        if self.feature_names is not None and len(self.feature_names) != self.corr_.shape[0]:
            raise ValueError(
                f"feature_names length ({len(self.feature_names)}) != n_features "
                f"({self.corr_.shape[0]})"
            )
        return self

    def _check_fitted(self) -> None:
        if self.corr_ is None or self.scores_ is None:
            raise RuntimeError("RedundancyAnalyzer is not fitted; call fit(X) first")

    @property
    def n_features(self) -> int:
        self._check_fitted()
        return int(self.corr_.shape[0])

    @property
    def score_vector(self) -> np.ndarray:
        """``(F,)`` float32 redundancy block for the ``fs_agent`` observation."""
        self._check_fitted()
        return self.scores_.copy()

    @property
    def matrix(self) -> np.ndarray:
        self._check_fitted()
        return self.corr_.copy()

    def groups(self, mask: np.ndarray | None = None) -> list[list[int]]:
        """Redundancy groups, optionally restricted to currently active features."""
        self._check_fitted()
        if mask is None:
            return [list(g) for g in self.groups_]
        active = np.asarray(mask, dtype=bool).reshape(-1)
        if active.size != self.n_features:
            raise ValueError(f"mask length {active.size} != n_features {self.n_features}")
        kept = []
        for g in self.groups_:
            members = [i for i in g if active[i]]
            if len(members) > 1:
                kept.append(members)
        return kept

    def pruning_candidates(
        self,
        importance: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        threshold: float | None = None,
    ) -> list[int]:
        """Features that can be pruned without losing the group's best signal.

        Inside every redundancy group keep the member with the largest global
        importance; the rest are candidates. ``threshold`` defaults to the
        analyzer's fitted correlation threshold.
        """
        self._check_fitted()
        imp = np.asarray(importance, dtype=np.float64).reshape(-1)
        if imp.size != self.n_features:
            raise ValueError(f"importance length {imp.size} != n_features {self.n_features}")
        tau = self.threshold if threshold is None else float(threshold)
        active = np.ones(self.n_features, bool) if mask is None else np.asarray(mask, bool)
        if active.size != self.n_features:
            raise ValueError(f"mask length {active.size} != n_features {self.n_features}")

        groups = (
            redundancy_groups(self.corr_, tau) if tau != self.threshold else self.groups_
        )
        prunable: list[int] = []
        for g in groups:
            members = [i for i in g if active[i]]
            if len(members) < 2:
                continue
            keep = max(members, key=lambda i: (imp[i], -i))
            prunable.extend(i for i in members if i != keep)
        return sorted(set(prunable))

    def describe(self, top_k: int = 5) -> dict:
        """Serialisable summary for logs / reports."""
        self._check_fitted()
        order = np.argsort(-self.scores_)[:top_k]
        names = list(self.feature_names) if self.feature_names is not None else None
        return {
            "metric": REDUNDANCY_METRIC,
            "threshold": self.threshold,
            "n_features": self.n_features,
            "n_groups": len(self.groups_),
            "groups": self.groups_,
            "group_names": (
                [[names[i] for i in g] for g in self.groups_] if names else None
            ),
            "most_redundant": [
                {"index": int(i), "name": names[int(i)] if names else f"f{i}",
                 "redundancy": float(self.scores_[i])}
                for i in order
            ],
        }
