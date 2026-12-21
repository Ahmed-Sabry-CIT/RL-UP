"""Offline SHAP audit and diagnostic plotting scripts (Matplotlib).

Produces strictly the diagnostic plots required by the project schedule:
- Pre- and post-optimization SHAP Summary (Beeswarm) plots
- SHAP Dependence plots (with automatic interaction feature coloring)
- Side-by-side Decision Boundary Audit Template (Pre- vs. Post-optimization)
- Verified JSON audit report
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .alignment import (
    active_feature_indices,
    expand_subspace_vector,
    select_feature_names,
    validate_mask,
)
from .online import (
    LocalMisclassifiedSHAPResult,
    _stratified_subsample,
    compute_treeshap_matrix,
)


@dataclass
class SHAPAuditSnapshot:
    """Offline SHAP snapshot for one classifier state (Pre- or Post-optimization)."""

    label: str
    X_eval: np.ndarray              # shape: (N, k)
    shap_values: np.ndarray         # shape: (N, k)
    mean_abs_subspace: np.ndarray   # shape: (k,)
    mean_abs_full: np.ndarray       # shape: (F,)
    mask: np.ndarray                # shape: (F,), bool
    feature_names_sub: list[str]
    feature_names_full: list[str]
    metrics: dict[str, float]


def compute_audit_snapshot(
    clf: Any,
    X_full: np.ndarray,
    y: np.ndarray | None = None,
    *,
    mask: np.ndarray | Sequence[bool | int] | None = None,
    feature_names: Sequence[str] | None = None,
    label: str = "Baseline",
    max_samples: int | None = 512,
    seed: int = 42,
    metrics: Mapping[str, float] | None = None,
) -> SHAPAuditSnapshot:
    """Extract TreeSHAP attributions for offline plotting."""
    X_arr = np.asarray(X_full, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X_full must be 2-D, got shape {X_arr.shape}.")
    F = X_arr.shape[1]
    m = np.ones(F, dtype=bool) if mask is None else validate_mask(mask, n_features=F)
    full_names = [f"f{i}" for i in range(F)] if feature_names is None else [str(c) for c in feature_names]
    sub_names = select_feature_names(full_names, m)

    X_eval = _stratified_subsample(X_arr[:, m], y, max_samples, np.random.default_rng(seed))
    shap_mat = compute_treeshap_matrix(clf, X_eval)

    mean_abs_sub = np.mean(np.abs(shap_mat), axis=0).astype(np.float64)
    return SHAPAuditSnapshot(
        label=label,
        X_eval=X_eval,
        shap_values=shap_mat,
        mean_abs_subspace=mean_abs_sub,
        mean_abs_full=expand_subspace_vector(mean_abs_sub, m, dtype=np.float32),
        mask=m,
        feature_names_sub=sub_names,
        feature_names_full=full_names,
        metrics={k: float(v) for k, v in (metrics or {}).items()},
    )


def _normalize_colors(values: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(values, 5), np.nanpercentile(values, 95)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.full(values.shape, 0.5, dtype=np.float64)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _draw_beeswarm(ax: plt.Axes, snapshot: SHAPAuditSnapshot, *, top_k: int = 12, seed: int = 42) -> Any:
    """Render a deterministic SHAP beeswarm onto ``ax``."""
    rng = np.random.default_rng(seed)
    k_show = min(int(top_k), snapshot.shap_values.shape[1])
    order_plot = np.argsort(snapshot.mean_abs_subspace)[::-1][:k_show][::-1]

    scatter = None
    for row_idx, feat_j in enumerate(order_plot):
        s_vals = snapshot.shap_values[:, feat_j]
        colors = _normalize_colors(snapshot.X_eval[:, feat_j])
        jitter = rng.uniform(-0.24, 0.24, size=len(s_vals))
        scatter = ax.scatter(
            s_vals,
            np.full(len(s_vals), row_idx, dtype=np.float64) + jitter,
            c=colors,
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            s=11,
            alpha=0.72,
            edgecolors="none",
        )

    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_yticks(np.arange(k_show))
    ax.set_yticklabels([snapshot.feature_names_sub[j] for j in order_plot], fontsize=8.5)
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return scatter


def plot_shap_summary_beeswarm(
    snapshot: SHAPAuditSnapshot,
    output_path: str | Path,
    *,
    top_k: int = 15,
    title: str | None = None,
) -> Path:
    """Save a standalone SHAP summary (beeswarm) plot."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    k_show = min(int(top_k), snapshot.shap_values.shape[1])

    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.36 * k_show + 1.4)))
    sc = _draw_beeswarm(ax, snapshot, top_k=k_show)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=28)
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low", "High"])
        cbar.set_label("Feature value", fontsize=8.5)
    ax.set_title(title or f"SHAP Summary (Beeswarm) — {snapshot.label}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_shap_dependence(
    snapshot: SHAPAuditSnapshot,
    feature: int | str,
    output_path: str | Path,
    *,
    interaction_feature: int | str | None = None,
    title: str | None = None,
) -> Path:
    """Save a SHAP dependence scatter plot (auto-selects strongest interaction feature)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _resolve(ref: int | str) -> int:
        if isinstance(ref, int):
            if not 0 <= ref < len(snapshot.feature_names_sub):
                raise IndexError(f"Feature index {ref} out of range.")
            return ref
        if ref not in snapshot.feature_names_sub:
            raise KeyError(f"Feature {ref!r} not found in active features.")
        return snapshot.feature_names_sub.index(ref)

    f_idx = _resolve(feature)
    x_vals, s_vals = snapshot.X_eval[:, f_idx], snapshot.shap_values[:, f_idx]

    if interaction_feature is None and snapshot.X_eval.shape[1] > 1:
        best_j, best_corr = None, -1.0
        for j in range(snapshot.X_eval.shape[1]):
            if j == f_idx:
                continue
            xj = snapshot.X_eval[:, j]
            if np.std(xj) < 1e-12 or np.std(s_vals) < 1e-12:
                continue
            corr = abs(float(np.corrcoef(xj, s_vals)[0, 1]))
            if np.isfinite(corr) and corr > best_corr:
                best_corr, best_j = corr, j
        inter_idx = best_j
    elif interaction_feature is not None:
        inter_idx = _resolve(interaction_feature)
    else:
        inter_idx = None

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if inter_idx is not None:
        sc = ax.scatter(x_vals, s_vals, c=snapshot.X_eval[:, inter_idx], cmap="coolwarm", s=18, alpha=0.78, edgecolors="none")
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(snapshot.feature_names_sub[inter_idx], fontsize=9)
    else:
        ax.scatter(x_vals, s_vals, color="#1f77b4", s=18, alpha=0.78, edgecolors="none")

    fname = snapshot.feature_names_sub[f_idx]
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xlabel(fname, fontsize=9.5)
    ax.set_ylabel(f"SHAP value for {fname}", fontsize=9.5)
    ax.set_title(title or f"SHAP Dependence — {fname} ({snapshot.label})", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _metrics_badge(snapshot: SHAPAuditSnapshot) -> str:
    F, active = len(snapshot.mask), int(snapshot.mask.sum())
    red = 100.0 * (1.0 - active / max(F, 1))
    line1 = f"Features: {active}/{F} ({red:.1f}% pruned)"
    parts = [
        f"{label}: {snapshot.metrics[key]:.4f}"
        for key, label in (("macro_f1", "Macro-F1"), ("gmean", "G-Mean"), ("pr_auc", "PR-AUC"))
        if key in snapshot.metrics
    ]
    return f"{line1}\n{'  |  '.join(parts)}" if parts else line1


def plot_decision_boundary_audit(
    pre_snapshot: SHAPAuditSnapshot,
    post_snapshot: SHAPAuditSnapshot,
    output_path: str | Path,
    *,
    top_k: int = 12,
    title: str | None = None,
) -> Path:
    """Side-by-side Pre- vs. Post-optimization SHAP summary (Decision Boundary Audit)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, max(5.2, 0.40 * top_k + 2.0)))
    _draw_beeswarm(axes[0], pre_snapshot, top_k=top_k)
    axes[0].set_title(
        f"Pre-Optimization ({pre_snapshot.label})\n{_metrics_badge(pre_snapshot)}",
        fontsize=9.5,
        fontweight="bold",
        color="#8b2635",
        pad=10,
    )

    sc_right = _draw_beeswarm(axes[1], post_snapshot, top_k=top_k)
    axes[1].set_title(
        f"Post-Optimization ({post_snapshot.label})\n{_metrics_badge(post_snapshot)}",
        fontsize=9.5,
        fontweight="bold",
        color="#1b5e20",
        pad=10,
    )

    fig.suptitle(
        title or "Decision Boundary Audit: Pre- vs. Post-MARL Optimization (TreeSHAP)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.14, right=0.89, wspace=0.38)
    if sc_right is not None:
        cax = fig.add_axes([0.915, 0.14, 0.014, 0.64])
        cbar = fig.colorbar(sc_right, cax=cax)
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low", "High"])
        cbar.set_label("Feature value", fontsize=9)

    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def export_audit_json(
    pre_snapshot: SHAPAuditSnapshot,
    post_snapshot: SHAPAuditSnapshot,
    local_result: LocalMisclassifiedSHAPResult,
    output_path: str | Path,
    *,
    top_k: int = 15,
) -> Path:
    """Save a verified JSON audit log of Pre/Post SHAP rankings and misclassified stats."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _top_list(snap: SHAPAuditSnapshot) -> list[dict[str, Any]]:
        order = np.argsort(snap.mean_abs_subspace)[::-1][:top_k]
        total = float(snap.mean_abs_subspace.sum()) or 1.0
        active_idx = active_feature_indices(snap.mask)
        return [
            {
                "feature": snap.feature_names_sub[int(j)],
                "original_index": int(active_idx[int(j)]),
                "mean_abs_shap": round(float(snap.mean_abs_subspace[int(j)]), 6),
                "share": round(float(snap.mean_abs_subspace[int(j)] / total), 6),
            }
            for j in order
        ]

    payload = {
        "pre_optimization": {
            "label": pre_snapshot.label,
            "n_features_active": int(pre_snapshot.mask.sum()),
            "n_features_total": int(len(pre_snapshot.mask)),
            "metrics": pre_snapshot.metrics,
            "top_features": _top_list(pre_snapshot),
        },
        "post_optimization": {
            "label": post_snapshot.label,
            "n_features_active": int(post_snapshot.mask.sum()),
            "n_features_total": int(len(post_snapshot.mask)),
            "feature_reduction_pct": round(
                100.0 * (1.0 - float(post_snapshot.mask.sum()) / max(len(post_snapshot.mask), 1)), 2
            ),
            "metrics": post_snapshot.metrics,
            "top_features": _top_list(post_snapshot),
        },
        "misclassified_local_shap": {
            "n_total_val": local_result.n_total_val,
            "n_misclassified": local_result.n_misclassified,
            "n_minority_misclassified": local_result.n_minority_misclassified,
            "explained_samples": int(len(local_result.sample_positions)),
        },
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
