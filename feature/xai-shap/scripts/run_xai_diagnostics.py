"""Offline XAI diagnostic runner: generates Pre/Post SHAP Summary, Dependence,
Decision Boundary Audit plots, and a JSON audit log.

Usage:
    # Standalone demo
    python scripts/run_xai_diagnostics.py --output-dir results

    # Directly on Saeed's prepared baselines dataset
    python scripts/run_xai_diagnostics.py \
        --processed-dir ../baselines/data/processed/fraud \
        --result-json ../baselines/results/fraud__lightgbm.json \
        --output-dir results/fraud
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xai_shap.bridges import (  # noqa: E402
    load_baselines_bundle,
    prepare_binary_env_data,
    sanity_check_against_baseline_top_features,
)
from xai_shap.offline import (  # noqa: E402
    compute_audit_snapshot,
    export_audit_json,
    plot_decision_boundary_audit,
    plot_shap_dependence,
    plot_shap_summary_beeswarm,
)
from xai_shap.online import DualRoleXAIExtractor  # noqa: E402


def _make_classifier(seed: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=80,
        learning_rate=0.08,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=1,
        random_state=seed,
        verbose=-1,
    )


def _eval_binary(clf, X_val: np.ndarray, y_val: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    proba = clf.predict_proba(X_val)[:, 1]
    pred = (proba >= threshold).astype(int)
    pos = y_val == 1
    sens = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    spec = float((pred[~pos] == 0).mean()) if (~pos).any() else 0.0
    return {
        "macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "gmean": float(np.sqrt(sens * spec)),
        "pr_auc": float(average_precision_score(y_val, proba)) if pos.any() else 0.0,
    }


def _load_data(args):
    if args.processed_dir:
        bundle = load_baselines_bundle(args.processed_dir, result_json=args.result_json)
        X_tr, y_tr, X_va, y_va = prepare_binary_env_data(
            bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
        )
        return (
            X_tr, y_tr, X_va, y_va,
            bundle.feature_names,
            bundle.val_row_ids,
            bundle.threshold if bundle.task == "binary" else 0.5,
            bundle.baseline_top_features,
            bundle.dataset,
        )

    X, y = make_classification(
        n_samples=2400,
        n_features=20,
        n_informative=7,
        n_redundant=5,
        weights=[0.93, 0.07],
        flip_y=0.02,
        random_state=args.seed,
    )
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=args.seed)
    return X_tr, y_tr, X_va, y_va, [f"feat_{i:02d}" for i in range(X.shape[1])], None, 0.5, [], "demo"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Pre/Post TreeSHAP diagnostic plots.")
    parser.add_argument("--processed-dir", type=str, default=None, help="Saeed baselines data/processed/<dataset>")
    parser.add_argument("--result-json", type=str, default=None, help="Saeed baselines results/<dataset>__<model>.json")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr, X_va, y_va, feature_names, val_row_ids, threshold, base_top, label = _load_data(args)
    F = X_tr.shape[1]
    full_mask = np.ones(F, dtype=bool)
    xai = DualRoleXAIExtractor(max_global_samples=512, max_misclassified=256, seed=args.seed)

    # 1. Pre-optimization baseline classifier (all F features)
    clf_pre = _make_classifier(args.seed).fit(X_tr, y_tr)
    pre_metrics = _eval_binary(clf_pre, X_va, y_va, threshold=threshold)
    global_pre = xai.extract_global(clf_pre, X_tr, y_tr, full_mask, normalize=True)

    # 2. Post-optimization example subspace (top 55% features by Global SHAP)
    keep_k = max(3, int(round(F * 0.55)))
    post_mask = np.zeros(F, dtype=bool)
    post_mask[np.argsort(global_pre.full_importance)[::-1][:keep_k]] = True

    clf_post = _make_classifier(args.seed).fit(X_tr[:, post_mask], y_tr)
    post_metrics = _eval_binary(clf_post, X_va[:, post_mask], y_va, threshold=threshold)

    # 3. Local SHAP on misclassified validation samples
    local_res = xai.extract_local_errors(
        clf_post, X_va[:, post_mask], y_va, post_mask, threshold=threshold, row_ids=val_row_ids
    )

    # 4. Generate Pre/Post Summary, Dependence, and Decision Boundary Audit plots
    pre_snap = compute_audit_snapshot(
        clf_pre, X_va, y_va, mask=full_mask, feature_names=feature_names,
        label=f"Static Baseline ({label})", metrics=pre_metrics, seed=args.seed,
    )
    post_snap = compute_audit_snapshot(
        clf_post, X_va, y_va, mask=post_mask, feature_names=feature_names,
        label=f"Post-Optimization ({label})", metrics=post_metrics, seed=args.seed,
    )

    outputs = [
        plot_shap_summary_beeswarm(pre_snap, out_dir / "shap_summary_pre.png"),
        plot_shap_summary_beeswarm(post_snap, out_dir / "shap_summary_post.png"),
        plot_shap_dependence(post_snap, int(np.argmax(post_snap.mean_abs_subspace)), out_dir / "shap_dependence_top.png"),
        plot_decision_boundary_audit(pre_snap, post_snap, out_dir / "decision_boundary_audit.png"),
        export_audit_json(pre_snap, post_snap, local_res, out_dir / "xai_audit_report.json"),
    ]

    if base_top:
        report_path = outputs[-1]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["baseline_sanity_check"] = sanity_check_against_baseline_top_features(
            global_pre.full_importance, feature_names, base_top
        )
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("XAI diagnostics complete:")
    for path in outputs:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
