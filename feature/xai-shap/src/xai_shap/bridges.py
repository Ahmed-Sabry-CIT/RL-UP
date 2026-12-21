"""Upstream & downstream integration bridges for ``feature/xai-shap``.

Upstream (Gate 1 — Saeed's ``feature/baselines``):
- Load frozen ``arrays.npz``, ``schema.json``, validation ``row_id``s, and
  optional baseline result JSONs (threshold + ``top_features``).
- Cross-check Global TreeSHAP rankings against Saeed's gain-based
  ``top_features`` (Spearman rank correlation + Top-K overlap).

Downstream (Gate 2 — Ahmed's ``JointFSDAEnv``, Shehab's ``pi_FS``,
Joseph's ``pi_DA``, Ziad Mostafa's ``marl-ppo``):
- ``prepare_binary_env_data`` adapts Saeed's splits (including multiclass
  datasets via one-vs-rest rare-class targeting if needed) into finite
  binary ``{0, 1}`` arrays satisfying ``JointFSDAEnv``'s strict contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class BaselinesBundle:
    """Loaded artefacts from Saeed's ``data/processed/<dataset>/`` contract."""

    dataset: str
    task: str
    target_names: list[str]
    feature_names: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    val_row_ids: np.ndarray | None
    threshold: float
    baseline_top_features: list[dict[str, Any]]
    schema: dict[str, Any]


def load_baselines_bundle(
    processed_dir: str | Path,
    *,
    result_json: str | Path | None = None,
) -> BaselinesBundle:
    """Load Saeed's frozen dataset artefacts (``arrays.npz`` + ``schema.json`` + ``val`` row_ids)."""
    pdir = Path(processed_dir)
    schema = json.loads((pdir / "schema.json").read_text(encoding="utf-8"))
    arrays = np.load(pdir / "arrays.npz")

    val_row_ids = None
    for ext in (".parquet", ".csv"):
        vpath = pdir / f"val{ext}"
        if vpath.exists():
            try:
                import pandas as pd

                frame = pd.read_parquet(vpath, columns=["row_id"]) if ext == ".parquet" else pd.read_csv(vpath, usecols=["row_id"])
                if "row_id" in frame.columns:
                    val_row_ids = frame["row_id"].to_numpy(dtype=np.int64)
            except Exception:
                val_row_ids = None
            break

    threshold = 0.5
    top_features: list[dict[str, Any]] = []
    if result_json is not None and Path(result_json).exists():
        rec = json.loads(Path(result_json).read_text(encoding="utf-8"))
        if rec.get("threshold") is not None:
            threshold = float(rec["threshold"])
        top_features = list(rec.get("top_features") or [])

    return BaselinesBundle(
        dataset=str(schema["dataset"]),
        task=str(schema["task"]),
        target_names=list(schema["target_names"]),
        feature_names=list(schema["feature_names"]),
        X_train=np.asarray(arrays["train_X"], dtype=np.float64),
        y_train=np.asarray(arrays["train_y"], dtype=int),
        X_val=np.asarray(arrays["val_X"], dtype=np.float64),
        y_val=np.asarray(arrays["val_y"], dtype=int),
        X_test=np.asarray(arrays["test_X"], dtype=np.float64),
        y_test=np.asarray(arrays["test_y"], dtype=int),
        val_row_ids=val_row_ids,
        threshold=threshold,
        baseline_top_features=top_features,
        schema=schema,
    )


def sanity_check_against_baseline_top_features(
    global_shap_full: np.ndarray,
    feature_names: Sequence[str],
    baseline_top_features: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare Global TreeSHAP ranking against Saeed's ``results/*.json["top_features"]``.

    Returns top-k set overlap and Spearman rank correlation over shared top features.
    """
    imp = np.asarray(global_shap_full, dtype=np.float64).reshape(-1)
    if imp.size != len(feature_names):
        raise ValueError("global_shap_full length must match feature_names length.")

    shap_order = np.argsort(imp)[::-1]
    k_eff = min(int(top_k), len(feature_names), len(baseline_top_features))
    shap_top = [str(feature_names[i]) for i in shap_order[:k_eff]]
    base_top = [str(entry["feature"]) for entry in baseline_top_features[:k_eff]]
    overlap = sorted(set(shap_top) & set(base_top))

    # Spearman rank correlation over features reported in baseline_top_features
    name_to_shap = {str(n): float(v) for n, v in zip(feature_names, imp)}
    shared = [e for e in baseline_top_features if str(e["feature"]) in name_to_shap]
    spearman = None
    if len(shared) >= 3:
        base_vals = np.array([float(e["importance"]) for e in shared], dtype=np.float64)
        shap_vals = np.array([name_to_shap[str(e["feature"])] for e in shared], dtype=np.float64)
        rb = np.argsort(np.argsort(base_vals)).astype(np.float64)
        rs = np.argsort(np.argsort(shap_vals)).astype(np.float64)
        if np.std(rb) > 0 and np.std(rs) > 0:
            spearman = float(np.corrcoef(rb, rs)[0, 1])

    return {
        "top_k": k_eff,
        "overlap_count": len(overlap),
        "overlap_ratio": round(len(overlap) / max(k_eff, 1), 4),
        "overlap_features": overlap,
        "spearman_rank_corr": None if spearman is None else round(spearman, 4),
        "shap_top_k": shap_top,
        "baseline_top_k": base_top,
    }


def prepare_binary_env_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    minority_label: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Adapt binary or multiclass baseline splits to ``JointFSDAEnv``'s binary contract.

    ``JointFSDAEnv`` requires finite 2-D arrays and binary labels ``{0, 1}`` with
    ``1`` as the minority class.  For binary inputs where ``1`` is already the
    minority class, labels are returned unchanged.  For multiclass inputs (e.g.
    Healthcare 3-class or Network 5-class), maps ``minority_label`` (default: the
    rarest class in ``y_train``) to ``1`` and all other classes to ``0``.
    """
    X_tr = np.nan_to_num(np.asarray(X_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X_va = np.nan_to_num(np.asarray(X_val, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.asarray(y_train, dtype=int).reshape(-1)
    y_va = np.asarray(y_val, dtype=int).reshape(-1)

    classes, counts = np.unique(y_tr, return_counts=True)
    if set(classes.tolist()) == {0, 1} and (y_tr == 1).sum() < (y_tr == 0).sum():
        return X_tr, y_tr, X_va, y_va

    target = int(classes[np.argmin(counts)]) if minority_label is None else int(minority_label)
    y_tr_bin = (y_tr == target).astype(int)
    y_va_bin = (y_va == target).astype(int)
    return X_tr, y_tr_bin, X_va, y_va_bin
