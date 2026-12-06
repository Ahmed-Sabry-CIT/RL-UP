"""Demonstration, action sweep, and visual diagnostics for Agent 2 (pi_DA)."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent2_da import Agent2Config, PDAgent, set_seed


def main():
    config = Agent2Config()
    set_seed(config.random_state)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y = make_classification(
        n_samples=1200, n_features=15, n_informative=8, n_redundant=3,
        n_classes=2, weights=[0.95, 0.05], flip_y=0.01,
        random_state=config.random_state
    )
    X = X.astype(np.float32)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=config.random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=config.random_state
    )

    baseline_model = RandomForestClassifier(
        n_estimators=150, class_weight="balanced",
        random_state=config.random_state, n_jobs=-1
    )
    baseline_model.fit(X_train, y_train)
    val_proba = baseline_model.predict_proba(X_val)
    val_pred = baseline_model.predict(X_val)

    print("Train:", X_train.shape, "| Validation:", X_val.shape, "| Test:", X_test.shape)
    print("Validation Macro-F1:", f1_score(y_val, val_pred, average="macro"))
    print("Classifier classes:", baseline_model.classes_)

    agent = PDAgent(config)
    observation = agent.observe(
        X_train, y_train, X_val, y_val,
        val_proba=val_proba,
        val_classes=baseline_model.classes_
    )

    print("Observation shape:", observation.shape)
    print("Expected fixed dimension:", 2 + 5 * config.n_clusters)
    print(agent.get_cluster_summary())

    action, log_prob, value = agent.act(deterministic=False)
    print("Action ID:", action)
    print("Decoded action:", agent.action_space.decode(action))
    print("Log probability:", float(log_prob))
    print("Critic value:", value.detach().cpu().numpy() if value is not None else None)

    X_augmented, y_augmented, augmentation_info = agent.execute(
        X_train, y_train, action, random_state=config.random_state
    )
    print("Before:", X_train.shape, "| After:", X_augmented.shape)
    print("Augmentation:", augmentation_info)

    def class_distribution(y):
        labels, counts = np.unique(y, return_counts=True)
        return dict(zip(labels.tolist(), counts.tolist()))

    def imbalance_ratio(y):
        counts = np.unique(y, return_counts=True)[1]
        return float(counts.max() / counts.min())

    print("Class distribution before:", class_distribution(y_train))
    print("Class distribution after: ", class_distribution(y_augmented))
    print("Imbalance ratio before:", imbalance_ratio(y_train))
    print("Imbalance ratio after: ", imbalance_ratio(y_augmented))

    action_rows = []
    mask = agent.get_action_mask()

    for action_id, spec in enumerate(agent.action_space.actions):
        if not mask[action_id]:
            action_rows.append({
                "action_id": action_id, "method": spec["method"],
                "cluster_id": spec["cluster_id"], "ratio": spec["ratio"],
                "status": "masked_invalid", "actual_method": None,
                "n_synthetic": 0, "fallback": False, "reason": None
            })
            continue
        try:
            Xa, ya, info = agent.execute(
                X_train, y_train, action_id, random_state=config.random_state
            )
            ok = (
                Xa.ndim == 2 and Xa.shape[1] == X_train.shape[1]
                and len(Xa) == len(ya) and np.isfinite(Xa).all()
            )
            action_rows.append({
                "action_id": action_id, "method": spec["method"],
                "cluster_id": spec["cluster_id"], "ratio": spec["ratio"],
                "status": "passed" if ok else "invalid_output",
                "actual_method": info["actual_method"],
                "n_synthetic": info["n_synthetic"],
                "fallback": info["fallback_used"],
                "reason": info["fallback_reason"]
            })
        except Exception as exc:
            action_rows.append({
                "action_id": action_id, "method": spec["method"],
                "cluster_id": spec["cluster_id"], "ratio": spec["ratio"],
                "status": "error", "actual_method": None,
                "n_synthetic": 0, "fallback": False,
                "reason": f"{type(exc).__name__}: {exc}"
            })

    action_results_df = pd.DataFrame(action_rows)
    print(action_results_df.to_string())

    summary = agent.get_cluster_summary()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    columns = ["density", "uncertainty", "error_rate"]
    titles = ["Local Density", "Prediction Uncertainty", "Local Error Rate"]
    for ax, col, title in zip(axes, columns, titles):
        ax.bar(summary["cluster_id"].astype(str), summary[col])
        ax.set_title(title)
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel(col.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(results_dir / "cluster_diagnostics.png", dpi=150)
    plt.close(fig)

    summary.to_csv(results_dir / "agent2_cluster_diagnostics.csv", index=False)
    action_results_df.to_csv(results_dir / "agent2_action_test_results.csv", index=False)
    torch.save(agent.policy.state_dict(), results_dir / "agent2_policy_initial.pth")
    print("Saved diagnostics and initial (untrained) policy weights.")


if __name__ == "__main__":
    main()
