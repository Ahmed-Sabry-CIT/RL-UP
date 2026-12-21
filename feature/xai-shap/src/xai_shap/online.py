"""Online TreeSHAP state-signal extractors for the MARL loop.

Implements the Dual-Role XAI signals required by the project schedule:
1. Global mean absolute SHAP vectors -> Agent 1 (pi_FS, Feature Selection),
   compatible with ``JointFSDAEnv(importance_provider=...)``.
2. Local SHAP attributions on misclassified validation samples -> Agent 2
   (pi_DA, Data Augmentation).

Supports binary and multiclass tree models (LightGBM, XGBoost, and
scikit-learn tree ensembles).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import shap

from .alignment import (
    active_feature_indices,
    align_sample_indices,
    expand_subspace_matrix,
    expand_subspace_vector,
    validate_alignment,
    validate_mask,
)


# ------------------------------------------------------------------ helpers
def _stratified_subsample(
    X: np.ndarray,
    y: np.ndarray | None,
    max_samples: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically subsample rows while preserving rare classes."""
    n = len(X)
    if max_samples is None or n <= max_samples:
        return X

    if y is None:
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
        return X[idx]

    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    selected: list[np.ndarray] = []
    budget = max_samples

    # Allocate rarest classes first so the minority class is never dropped
    for rank, cls in enumerate(classes[np.argsort(counts)]):
        cls_idx = np.flatnonzero(y_arr == cls)
        left = len(classes) - rank
        share = max(1, int(round(max_samples * (len(cls_idx) / n))))
        take = min(len(cls_idx), share, max(1, budget - (left - 1)))
        selected.append(rng.choice(cls_idx, size=take, replace=False))
        budget -= take

    idx = np.sort(np.concatenate(selected)).astype(np.int64)
    if idx.size < max_samples:
        pool = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        extra = rng.choice(pool, size=min(len(pool), max_samples - idx.size), replace=False)
        idx = np.sort(np.concatenate([idx, extra]))
    return X[idx]


def _normalize_shap_output(
    raw: Any,
    n_samples: int,
    n_features: int,
    *,
    target_classes: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize ``shap.TreeExplainer.shap_values`` output to shape ``(N, k)``."""
    if hasattr(raw, "values"):
        raw = raw.values

    if isinstance(raw, list):
        stacked = np.stack([np.asarray(a, dtype=np.float64) for a in raw], axis=-1)
    else:
        stacked = np.asarray(raw, dtype=np.float64)

    if stacked.ndim == 3:
        n_cls = stacked.shape[2]
        if n_cls == 2:
            # Binary: use positive / minority class (index 1)
            arr = stacked[:, :, 1]
        elif target_classes is not None:
            # Multiclass local: keep signed attribution for each sample's true class
            cls_idx = np.clip(np.asarray(target_classes, dtype=int), 0, n_cls - 1)
            arr = stacked[np.arange(n_samples), :, cls_idx]
        else:
            # Multiclass global: mean magnitude across classes
            arr = np.mean(np.abs(stacked), axis=-1)
    elif stacked.ndim == 1 and n_samples == 1:
        arr = stacked.reshape(1, -1)
    else:
        arr = stacked

    if arr.shape != (n_samples, n_features):
        raise ValueError(f"Unexpected SHAP shape {arr.shape}; expected ({n_samples}, {n_features}).")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def compute_treeshap_matrix(
    clf: Any,
    X_eval: np.ndarray,
    *,
    target_classes: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a 2-D ``(N, k)`` TreeSHAP matrix for a fitted tree classifier."""
    X_arr = np.asarray(X_eval, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X_eval must be 2-D, got shape {X_arr.shape}.")
    n, k = X_arr.shape
    if n == 0:
        return np.empty((0, k), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*TreeExplainer shap values output has changed.*",
            category=UserWarning,
        )
        explainer = shap.TreeExplainer(clf)
        raw = explainer.shap_values(X_arr)

    return _normalize_shap_output(raw, n, k, target_classes=target_classes)


def _predict_labels_and_proba(
    clf: Any,
    X: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted integer labels and probability matrix."""
    proba = np.asarray(clf.predict_proba(X), dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    classes = np.asarray(getattr(clf, "classes_", np.arange(proba.shape[1])))
    if proba.shape[1] == 2:
        pred = np.where(proba[:, 1] >= threshold, classes[1], classes[0]).astype(int)
    else:
        pred = classes[np.argmax(proba, axis=1)].astype(int)
    return pred, proba


# ---------------------------------------------------- Role 1: Global TreeSHAP
@dataclass
class GlobalSHAPResult:
    """Global mean absolute SHAP importance vector for Agent 1 (pi_FS)."""

    subspace_importance: np.ndarray  # shape: (mask.sum(),), non-negative
    full_importance: np.ndarray      # shape: (F,), zeros on pruned features
    active_indices: np.ndarray       # shape: (mask.sum(),)
    n_samples_used: int


class TreeSHAPImportanceProvider:
    """Global mean ``|SHAP|`` provider plugged into ``JointFSDAEnv``.

    Matches ``Env-mdp/Docs/INTERFACE_CONTRACT.md``:
    ``provider(clf, X_sub, y, mask) -> ndarray[mask.sum()]`` (non-negative).
    """

    def __init__(self, *, max_samples: int | None = 512, seed: int = 42) -> None:
        self.max_samples = max_samples
        self.seed = int(seed)
        self.last_result: GlobalSHAPResult | None = None

    def extract_global(
        self,
        clf: Any,
        X_sub: np.ndarray,
        y: np.ndarray | None,
        mask: np.ndarray | Sequence[bool | int],
        *,
        normalize: bool = False,
    ) -> GlobalSHAPResult:
        """Compute global mean ``|SHAP|`` on ``X_sub`` and align it to length ``F``."""
        m = validate_mask(mask)
        X_arr = np.asarray(X_sub, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != int(m.sum()):
            raise ValueError(f"X_sub shape {X_arr.shape} != (*, {int(m.sum())}).")

        X_eval = _stratified_subsample(X_arr, y, self.max_samples, np.random.default_rng(self.seed))
        shap_mat = compute_treeshap_matrix(clf, X_eval)
        validate_alignment(X_eval, m, shap_mat)

        sub_imp = np.clip(np.mean(np.abs(shap_mat), axis=0), 0.0, None).astype(np.float64)
        if normalize:
            total = float(sub_imp.sum())
            sub_imp = sub_imp / total if total > 0.0 else np.full_like(sub_imp, 1.0 / sub_imp.size)

        result = GlobalSHAPResult(
            subspace_importance=sub_imp,
            full_importance=expand_subspace_vector(sub_imp, m, dtype=np.float32),
            active_indices=active_feature_indices(m),
            n_samples_used=len(X_eval),
        )
        self.last_result = result
        return result

    def __call__(
        self,
        clf: Any,
        X_sub: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """``JointFSDAEnv`` plug-in hook: returns non-negative vector of length ``mask.sum()``."""
        return self.extract_global(clf, X_sub, y, mask, normalize=False).subspace_importance


# ----------------------------------------- Role 2: Local Misclassified SHAP
@dataclass
class LocalMisclassifiedSHAPResult:
    """Local SHAP attributions on misclassified validation samples for Agent 2 (pi_DA)."""

    sample_positions: np.ndarray          # shape: (M,), positions in X_val
    sample_row_ids: np.ndarray            # shape: (M,), aligned row_id (or positions)
    y_true: np.ndarray                    # shape: (M,)
    y_pred: np.ndarray                    # shape: (M,)
    y_proba: np.ndarray                   # shape: (M, C)
    local_shap_subspace: np.ndarray       # shape: (M, mask.sum())
    local_shap_full: np.ndarray           # shape: (M, F), zeros on pruned features
    mean_abs_error_shap_full: np.ndarray  # shape: (F,), normalized mean |SHAP| on errors
    n_total_val: int
    n_misclassified: int
    n_minority_misclassified: int


class LocalMisclassifiedSHAPExtractor:
    """Extracts local TreeSHAP attributions strictly on misclassified validation rows."""

    def __init__(self, *, max_misclassified: int = 256, seed: int = 42) -> None:
        self.max_misclassified = int(max_misclassified)
        self.seed = int(seed)
        self.last_result: LocalMisclassifiedSHAPResult | None = None

    def extract(
        self,
        clf: Any,
        X_val_sub: np.ndarray,
        y_val: np.ndarray,
        mask: np.ndarray | Sequence[bool | int],
        *,
        threshold: float = 0.5,
        row_ids: np.ndarray | Sequence[int] | None = None,
    ) -> LocalMisclassifiedSHAPResult:
        """Find misclassified validation samples and compute their local SHAP values."""
        m = validate_mask(mask)
        X_arr = np.asarray(X_val_sub, dtype=np.float64)
        y_arr = np.asarray(y_val, dtype=int).reshape(-1)
        F, k = m.size, int(m.sum())

        if X_arr.ndim != 2 or X_arr.shape[1] != k:
            raise ValueError(f"X_val_sub shape {X_arr.shape} != (*, {k}).")
        if X_arr.shape[0] != y_arr.size:
            raise ValueError(f"X_val_sub rows ({X_arr.shape[0]}) != y_val length ({y_arr.size}).")

        pred, proba = _predict_labels_and_proba(clf, X_arr, threshold=threshold)
        miss_mask = pred != y_arr
        all_miss = np.flatnonzero(miss_mask).astype(np.int64)

        classes, counts = np.unique(y_arr, return_counts=True)
        is_minority = y_arr != int(classes[np.argmax(counts)])
        n_minority_miss = int(np.sum(miss_mask & is_minority))

        # Cap explained errors while prioritizing minority-class errors
        if all_miss.size > self.max_misclassified:
            rng = np.random.default_rng(self.seed)
            min_miss = np.flatnonzero(miss_mask & is_minority).astype(np.int64)
            maj_miss = np.flatnonzero(miss_mask & ~is_minority).astype(np.int64)
            if min_miss.size >= self.max_misclassified:
                chosen = np.sort(rng.choice(min_miss, size=self.max_misclassified, replace=False))
            else:
                rem = self.max_misclassified - min_miss.size
                extra = rng.choice(maj_miss, size=min(rem, maj_miss.size), replace=False)
                chosen = np.sort(np.concatenate([min_miss, extra]))
        else:
            chosen = all_miss

        aligned_ids = align_sample_indices(chosen, row_ids=row_ids, n_samples=len(y_arr))

        if chosen.size == 0:
            res = LocalMisclassifiedSHAPResult(
                sample_positions=chosen,
                sample_row_ids=aligned_ids,
                y_true=y_arr[chosen],
                y_pred=pred[chosen],
                y_proba=proba[chosen],
                local_shap_subspace=np.empty((0, k), dtype=np.float32),
                local_shap_full=np.empty((0, F), dtype=np.float32),
                mean_abs_error_shap_full=np.zeros(F, dtype=np.float32),
                n_total_val=len(y_arr),
                n_misclassified=0,
                n_minority_misclassified=0,
            )
            self.last_result = res
            return res

        X_miss, y_miss = X_arr[chosen], y_arr[chosen]
        clf_classes = getattr(clf, "classes_", None)
        target_cols = None
        if clf_classes is not None and len(clf_classes) > 2:
            cls_to_col = {int(c): i for i, c in enumerate(clf_classes)}
            target_cols = np.array([cls_to_col.get(int(v), 0) for v in y_miss], dtype=int)

        shap_sub = compute_treeshap_matrix(clf, X_miss, target_classes=target_cols)
        validate_alignment(X_miss, m, shap_sub)

        shap_full = expand_subspace_matrix(shap_sub, m, dtype=np.float32)
        mean_abs = np.mean(np.abs(shap_full), axis=0).astype(np.float32)
        total = float(mean_abs.sum())
        if total > 0.0:
            mean_abs = mean_abs / total

        res = LocalMisclassifiedSHAPResult(
            sample_positions=chosen,
            sample_row_ids=aligned_ids,
            y_true=y_miss,
            y_pred=pred[chosen],
            y_proba=proba[chosen],
            local_shap_subspace=shap_sub.astype(np.float32),
            local_shap_full=shap_full,
            mean_abs_error_shap_full=mean_abs,
            n_total_val=len(y_arr),
            n_misclassified=int(all_miss.size),
            n_minority_misclassified=n_minority_miss,
        )
        self.last_result = res
        return res


# ------------------------------------------------------ Unified Dual-Role API
class DualRoleXAIExtractor:
    """Combines Global SHAP (for ``pi_FS``) and Local Error SHAP (for ``pi_DA``)."""

    def __init__(
        self,
        *,
        max_global_samples: int | None = 512,
        max_misclassified: int = 256,
        seed: int = 42,
    ) -> None:
        self.importance_provider = TreeSHAPImportanceProvider(
            max_samples=max_global_samples, seed=seed
        )
        self.local_extractor = LocalMisclassifiedSHAPExtractor(
            max_misclassified=max_misclassified, seed=seed
        )

    def extract_global(
        self,
        clf: Any,
        X_sub: np.ndarray,
        y: np.ndarray | None,
        mask: np.ndarray | Sequence[bool | int],
        *,
        normalize: bool = True,
    ) -> GlobalSHAPResult:
        return self.importance_provider.extract_global(clf, X_sub, y, mask, normalize=normalize)

    def extract_local_errors(
        self,
        clf: Any,
        X_val_sub: np.ndarray,
        y_val: np.ndarray,
        mask: np.ndarray | Sequence[bool | int],
        *,
        threshold: float = 0.5,
        row_ids: np.ndarray | Sequence[int] | None = None,
    ) -> LocalMisclassifiedSHAPResult:
        return self.local_extractor.extract(
            clf, X_val_sub, y_val, mask, threshold=threshold, row_ids=row_ids
        )
