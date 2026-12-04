"""Lower-dimensional subspace projection for the selected feature mask.

``pi_FS`` does not edit the data itself: it emits a mask, and every downstream
consumer (the classifier, TreeSHAP, ``pi_DA``) works on ``X[:, mask]`` of width
``k = mask.sum()``. This module owns that projection and its inverse, with
explicit shape checks so mask/action dimension bugs fail loudly at the boundary
instead of silently training on misaligned columns.

Reference: Shehab — Day 8, "test lower-dimensional subspace projection and debug
mask/action dimensions with the environment".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _validate_mask(mask: np.ndarray | Sequence[bool | int], n_features: int | None = None) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size == 0:
        raise ValueError("mask must be non-empty")
    if n_features is not None and m.size != n_features:
        raise ValueError(f"mask length {m.size} != n_features {n_features}")
    if not m.any():
        raise ValueError("mask must activate at least one feature")
    return m


@dataclass(frozen=True)
class SubspaceProjection:
    """A validated mask plus projection/expansion and retention diagnostics."""

    mask: np.ndarray
    feature_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        m = _validate_mask(self.mask)
        if self.feature_names is not None and len(self.feature_names) != m.size:
            raise ValueError(
                f"feature_names length ({len(self.feature_names)}) != n_features ({m.size})"
            )
        object.__setattr__(self, "mask", m)

    # ------------------------------------------------------------- geometry
    @property
    def n_features(self) -> int:
        return int(self.mask.size)

    @property
    def n_selected(self) -> int:
        return int(self.mask.sum())

    @property
    def indices(self) -> np.ndarray:
        return np.flatnonzero(self.mask).astype(np.int64)

    @property
    def selected_names(self) -> tuple[str, ...]:
        if self.feature_names is None:
            return tuple(f"f{i}" for i in self.indices)
        return tuple(self.feature_names[i] for i in self.indices)

    def project(self, X: np.ndarray) -> np.ndarray:
        """``(N, F) -> (N, k)`` with columns in original order."""
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {arr.shape}")
        if arr.shape[1] != self.n_features:
            raise ValueError(f"X has {arr.shape[1]} columns, mask expects {self.n_features}")
        return arr[:, self.mask]

    def expand_matrix(self, X_sub: np.ndarray, *, fill: float = 0.0) -> np.ndarray:
        """``(N, k) -> (N, F)``, pruned columns set to ``fill`` (0 by contract)."""
        arr = np.asarray(X_sub)
        if arr.ndim != 2:
            raise ValueError(f"X_sub must be 2-D, got shape {arr.shape}")
        if arr.shape[1] != self.n_selected:
            raise ValueError(
                f"X_sub has {arr.shape[1]} columns, mask activates {self.n_selected}"
            )
        full = np.full((arr.shape[0], self.n_features), fill, dtype=arr.dtype)
        full[:, self.mask] = arr
        return full

    def expand_vector(self, values: np.ndarray, *, fill: float = 0.0) -> np.ndarray:
        """``(k,) -> (F,)``, e.g. a subspace importance vector back to full width."""
        arr = np.asarray(values).reshape(-1)
        if arr.size != self.n_selected:
            raise ValueError(f"vector length {arr.size} != active features {self.n_selected}")
        full = np.full(self.n_features, fill, dtype=np.float64 if arr.dtype.kind == "f" else arr.dtype)
        full[self.mask] = arr
        return full

    # ---------------------------------------------------------- diagnostics
    def retained_variance(self, X: np.ndarray) -> float:
        """Share of total feature variance kept in the subspace (1.0 = no loss)."""
        arr = np.asarray(X, dtype=np.float64)
        total = float(arr.var(axis=0).sum())
        if total <= 0.0:
            return 1.0
        return float(arr[:, self.mask].var(axis=0).sum() / total)

    def retained_importance(self, importance: np.ndarray) -> float:
        """Share of the global importance mass kept (needs a normalised vector)."""
        imp = np.asarray(importance, dtype=np.float64).reshape(-1)
        if imp.size != self.n_features:
            raise ValueError(f"importance length {imp.size} != n_features {self.n_features}")
        total = float(imp.sum())
        if total <= 0.0:
            return 0.0
        return float(imp[self.mask].sum() / total)

    def report(
        self,
        X: np.ndarray | None = None,
        importance: np.ndarray | None = None,
    ) -> dict:
        out = {
            "n_features": self.n_features,
            "n_selected": self.n_selected,
            "feature_reduction": 1.0 - self.n_selected / self.n_features,
            "selected_indices": self.indices.tolist(),
            "selected_names": list(self.selected_names),
        }
        if X is not None:
            out["retained_variance"] = self.retained_variance(X)
        if importance is not None:
            out["retained_importance"] = self.retained_importance(importance)
        return out

    def validate(self, X: np.ndarray, values: np.ndarray) -> None:
        """Assert strict dimensional alignment between the mask and a signal."""
        projected = self.project(X)
        arr = np.asarray(values)
        if arr.ndim == 1:
            if arr.size != self.n_selected:
                raise ValueError(
                    f"signal length {arr.size} != active features {self.n_selected}"
                )
        elif arr.ndim == 2:
            if arr.shape != projected.shape:
                raise ValueError(
                    f"signal shape {arr.shape} != projected shape {projected.shape}"
                )
        else:
            raise ValueError(f"signal must be 1-D or 2-D, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("signal contains NaN/Inf")
