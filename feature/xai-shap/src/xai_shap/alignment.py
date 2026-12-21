"""Feature and sample indexing alignment utilities for masked subspaces.

When Agent 1 (pi_FS) prunes features with a binary mask ``m_t in {0, 1}^F``,
downstream tree classifiers and TreeSHAP operate on the projected matrix
``X_sub = X[:, mask]`` of width ``k = mask.sum()``.  These helpers guarantee
lossless, verified round-trip mapping between projected subspace indices
``[0, k)`` and the frozen full feature schema ``[0, F)``, as well as stable
``row_id`` alignment for misclassified validation samples.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def validate_mask(mask: np.ndarray | Sequence[bool | int], n_features: int | None = None) -> np.ndarray:
    """Validate and coerce a binary feature mask to a 1-D boolean array."""
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    if arr.size == 0:
        raise ValueError("Feature mask must be non-empty.")
    if n_features is not None and arr.size != n_features:
        raise ValueError(f"Mask length {arr.size} does not match expected n_features={n_features}.")
    if not arr.any():
        raise ValueError("Feature mask must have at least one active (True) feature.")
    return arr


def active_feature_indices(mask: np.ndarray | Sequence[bool | int]) -> np.ndarray:
    """Return sorted original column indices ``0..F-1`` where ``mask`` is True."""
    m = validate_mask(mask)
    return np.flatnonzero(m).astype(np.int64)


def select_feature_names(
    feature_names: Sequence[str] | None,
    mask: np.ndarray | Sequence[bool | int],
) -> list[str]:
    """Return active feature names in exact projected column order."""
    m = validate_mask(mask)
    if feature_names is None:
        return [f"f{i}" for i in active_feature_indices(m)]
    if len(feature_names) != m.size:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != mask length ({m.size})."
        )
    return [str(feature_names[i]) for i in active_feature_indices(m)]


def expand_subspace_vector(
    sub_values: np.ndarray | Sequence[float],
    mask: np.ndarray | Sequence[bool | int],
    *,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Scatter a 1-D subspace vector of length ``mask.sum()`` into length ``F``.

    Pruned/masked-out features receive ``0.0``.
    """
    m = validate_mask(mask)
    sub = np.asarray(sub_values, dtype=np.float64).reshape(-1)
    expected = int(m.sum())
    if sub.size != expected:
        raise ValueError(
            f"Subspace vector length ({sub.size}) != active mask count ({expected})."
        )
    full = np.zeros(m.size, dtype=dtype)
    full[m] = sub.astype(dtype, copy=False)
    return full


def expand_subspace_matrix(
    sub_matrix: np.ndarray,
    mask: np.ndarray | Sequence[bool | int],
    *,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Scatter a 2-D subspace matrix ``(N, mask.sum())`` into ``(N, F)``.

    Pruned/masked-out columns receive ``0.0``.
    """
    m = validate_mask(mask)
    sub = np.asarray(sub_matrix, dtype=np.float64)
    if sub.ndim != 2:
        raise ValueError(f"Expected 2-D subspace matrix, got shape {sub.shape}.")
    expected = int(m.sum())
    if sub.shape[1] != expected:
        raise ValueError(
            f"Subspace matrix width ({sub.shape[1]}) != active mask count ({expected})."
        )
    full = np.zeros((sub.shape[0], m.size), dtype=dtype)
    full[:, m] = sub.astype(dtype, copy=False)
    return full


def align_sample_indices(
    local_positions: np.ndarray | Sequence[int],
    row_ids: np.ndarray | Sequence[int] | None = None,
    *,
    n_samples: int | None = None,
) -> np.ndarray:
    """Map positional indices in a split to stable ``row_id`` values if provided."""
    pos = np.asarray(local_positions, dtype=np.int64).reshape(-1)
    if n_samples is not None and pos.size > 0:
        if pos.min() < 0 or pos.max() >= n_samples:
            raise IndexError(
                f"Sample positions out of bounds [0, {n_samples}): min={pos.min()}, max={pos.max()}."
            )
    if row_ids is None:
        return pos.copy()
    ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
    if n_samples is not None and ids.size != n_samples:
        raise ValueError(f"row_ids length ({ids.size}) != n_samples ({n_samples}).")
    return ids[pos]


def validate_alignment(
    X_sub: np.ndarray,
    mask: np.ndarray | Sequence[bool | int],
    shap_sub: np.ndarray,
    n_features_full: int | None = None,
) -> None:
    """Assert strict dimensional alignment between ``X_sub``, ``mask``, and ``shap_sub``."""
    m = validate_mask(mask, n_features=n_features_full)
    X_arr = np.asarray(X_sub)
    s_arr = np.asarray(shap_sub)
    if X_arr.ndim != 2:
        raise ValueError(f"X_sub must be 2-D, got shape {X_arr.shape}.")
    active = int(m.sum())
    if X_arr.shape[1] != active:
        raise ValueError(
            f"X_sub has {X_arr.shape[1]} columns, but mask has {active} active features."
        )
    if s_arr.ndim == 1:
        if s_arr.size != active:
            raise ValueError(
                f"1-D SHAP vector length ({s_arr.size}) != active features ({active})."
            )
    elif s_arr.ndim == 2:
        if s_arr.shape != X_arr.shape:
            raise ValueError(
                f"2-D SHAP matrix shape {s_arr.shape} != X_sub shape {X_arr.shape}."
            )
    else:
        raise ValueError(f"SHAP array must be 1-D or 2-D after reduction, got shape {s_arr.shape}.")
    if not np.isfinite(s_arr).all():
        raise ValueError("SHAP output contains NaN or Inf values.")
