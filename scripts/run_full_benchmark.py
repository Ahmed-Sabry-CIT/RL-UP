"""End-to-end Multi-Algorithm MARL + Multi-Method XAI Benchmark Suite.

Runs a reproducible, leakage-free evaluation across:
- Datasets  : fraud, healthcare, network (Saeed's frozen splits in data/processed/)
- Algorithms: CTDE MAPPO, CTDE MA-A2C, Multi-Agent Branching Double DQN (MA-BDQN)
- Modes     : static, fs_only, da_only, joint (full ablation for MAPPO; joint for all 3 RL algos)
- Classifiers: LightGBM (multi-seed) + XGBoost cross-check
- Metrics   : Average cumulative reward, convergence loss, success rate (30-60% FS + F1 gain),
              average episode length, Macro-F1 / G-Mean / PR-AUC (both contract t=0.5 and
              validation-tuned threshold), execution time & downstream inference speedup
- XAI (4 methods):
    1. TreeSHAP (Pre/Post Beeswarm, Dependence, Decision Boundary Audit on REAL data)
    2. LIME Tabular on actual pi_FS & pi_DA policy decisions
    3. Integrated Gradients Saliency on PyTorch agent policies
    4. Counterfactual Explanations + Surrogate Decision-Tree Policy Rules
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (
    ROOT / "src",
    ROOT / "feature/agent1-fs/src",
    ROOT / "feature/agent2-da/src",
    ROOT / "feature/xai-shap/src",
    ROOT / "feature/marl-ppo/src",
    ROOT / "feature/marl-ppo/scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from algorithms import ALGORITHMS, MARLConfig, build_trainer, train_algorithm
from integration import DA, FS, IntegratedEnv, compute_metrics
from xai_shap.bridges import load_baselines_bundle, prepare_binary_env_data
from xai_shap.offline import (
    compute_audit_snapshot,
    export_audit_json,
    plot_decision_boundary_audit,
    plot_shap_dependence,
    plot_shap_summary_beeswarm,
)
from xai_shap.online import DualRoleXAIExtractor
from xai_shap.policy_xai import explain_trained_marl_decisions, format_da_action_label


def load_real_binary_dataset(dataset: str):
    """Load Saeed's frozen processed split and convert multiclass -> binary rarest-class-vs-rest."""
    pdir = ROOT / "data" / "processed" / dataset
    bundle = load_baselines_bundle(pdir)
    X_tr, y_tr, X_va, y_va = prepare_binary_env_data(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
    )
    labels, counts = np.unique(bundle.y_train, return_counts=True)
    if set(labels.tolist()) == {0, 1} and (bundle.y_train == 1).sum() < (bundle.y_train == 0).sum():
        target = 1
    else:
        target = int(labels[np.argmin(counts)])
    X_te = np.nan_to_num(np.asarray(bundle.X_test, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_te = (bundle.y_test == target).astype(int)
    return X_tr, y_tr, X_va, y_va, X_te, y_te, bundle.feature_names, bundle.val_row_ids, target


def tune_binary_threshold(y_val: np.ndarray, val_proba: np.ndarray) -> float:
    """Select threshold maximizing validation Macro-F1 (ties broken by G-Mean)."""
    grid = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), np.quantile(val_proba, np.linspace(0.05, 0.99, 40))]))
    best_t, best_key = 0.5, (-1.0, -1.0)
    for t in grid:
        pred = (val_proba >= t).astype(int)
        m = compute_metrics(y_val, pred, val_proba)
        key = (m["macro_f1"], m["gmean"])
        if key > best_key:
            best_key = key
            best_t = float(t)
    return best_t


def evaluate_policy_on_validation_and_test(
    env: IntegratedEnv,
    trainer: Any | None,
    mode: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    n_eval_episodes: int = 5,
    static_val_f1: float = 0.0,
) -> dict[str, Any]:
    """Select best configuration strictly on validation, then evaluate ONCE on test."""
    if mode == "static" or trainer is None:
        t0 = time.perf_counter()
        env.reset(seed=seed + 30000)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        clf = env.classifier
        mask = env.mask.copy()
        n_synth = 0
        actual_method = "none"
        val_m = dict(env.last)
        val_proba = clf.predict_proba(env.X_val[:, mask])[:, 1]
        tuned_th = tune_binary_threshold(env.y_val, val_proba)

        ti0 = time.perf_counter()
        test_proba = clf.predict_proba(X_test[:, mask])[:, 1]
        infer_ms = (time.perf_counter() - ti0) * 1000.0
        test_m = compute_metrics(y_test, (test_proba >= 0.5).astype(int), test_proba)
        test_m_tuned = compute_metrics(y_test, (test_proba >= tuned_th).astype(int), test_proba)
        return {
            "clf": clf,
            "mask": mask,
            "n_synth": n_synth,
            "actual_method": actual_method,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "test_metrics_tuned": test_m_tuned,
            "tuned_threshold": tuned_th,
            "eval_avg_return": 0.0,
            "eval_avg_ep_len": 0.0,
            "eval_success_rate": 0.0,
            "inference_ms": infer_ms,
            "fit_ms": fit_ms,
            "best_action_summary": "Static All-Features (no augmentation)",
        }

    trainer.eval_mode()
    best = None
    ep_returns, ep_lengths, ep_successes = [], [], []

    for ep in range(n_eval_episodes):
        ep_seed = seed + 30000 + ep
        torch.manual_seed(ep_seed)
        obs, _ = env.reset(seed=ep_seed)
        ep_ret = 0.0
        ep_len = 0
        ep_hit_target = False
        while env.agents:
            actions, mask_np, aid, *_ = trainer.action(obs, deterministic=(ep == 0))
            obs, rew, _, _, info = env.step(actions)
            ep_ret += float(rew[FS])
            ep_len += 1
            m = env.last
            red = 1.0 - float(env.mask.mean())
            # Success criterion: improves validation Macro-F1 over static AND sits in 30-60% reduction (for FS/Joint)
            in_band = (0.30 <= red <= 0.60) if mode in ("joint", "fs_only") else True
            if m["macro_f1"] > static_val_f1 + 1e-4 and in_band:
                ep_hit_target = True

            # Validation selection key: prioritize in-band (30-60% reduction) for joint/fs_only, then Macro-F1 & G-Mean
            band_bonus = 1 if (0.30 <= red <= 0.60) else 0
            if mode == "da_only":
                key = (1, float(m["macro_f1"]), float(m["gmean"]), -int(env.n_synth))
            else:
                key = (band_bonus, float(m["macro_f1"]), float(m["gmean"]), -int(env.mask.sum()))
            if best is None or key > best[0]:
                da_spec = trainer.space.decode(int(aid))
                best = (
                    key,
                    env.classifier,
                    env.mask.copy(),
                    int(env.n_synth),
                    str(env.team_augmenter.actual_method),
                    dict(m),
                    format_da_action_label(da_spec),
                )
        ep_returns.append(ep_ret)
        ep_lengths.append(ep_len)
        ep_successes.append(1.0 if ep_hit_target else 0.0)

    _, clf, mask, n_synth, actual_method, val_m, act_label = best
    val_proba = clf.predict_proba(env.X_val[:, mask])[:, 1]
    tuned_th = tune_binary_threshold(env.y_val, val_proba)

    ti0 = time.perf_counter()
    test_proba = clf.predict_proba(X_test[:, mask])[:, 1]
    infer_ms = (time.perf_counter() - ti0) * 1000.0
    test_m = compute_metrics(y_test, (test_proba >= 0.5).astype(int), test_proba)
    test_m_tuned = compute_metrics(y_test, (test_proba >= tuned_th).astype(int), test_proba)

    return {
        "clf": clf,
        "mask": mask,
        "n_synth": n_synth,
        "actual_method": actual_method,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "test_metrics_tuned": test_m_tuned,
        "tuned_threshold": tuned_th,
        "eval_avg_return": float(np.mean(ep_returns)),
        "eval_avg_ep_len": float(np.mean(ep_lengths)),
        "eval_success_rate": float(np.mean(ep_successes)),
        "inference_ms": infer_ms,
        "fit_ms": 0.0,
        "best_action_summary": act_label,
    }


def _run_dataset_bundle(bundle_args: dict[str, Any]) -> dict[str, Any]:
    """Run all jobs for a single dataset inside one worker (loads dataset ONCE, minimal RAM)."""
    import gc
    torch.set_num_threads(2)
    dataset = bundle_args["dataset"]
    jobs = bundle_args["jobs"]
    out_dir = Path(bundle_args["out_dir"])

    X_tr, y_tr, X_va, y_va, X_te, y_te, feat_names, val_row_ids, target = load_real_binary_dataset(dataset)
    summaries: list[dict] = []
    all_updates: list[dict] = []

    for idx_j, job in enumerate(jobs, start=1):
        algorithm = job["algorithm"]
        mode = job["mode"]
        model = job["model"]
        seed = int(job["seed"])
        updates = int(job["updates"])
        episodes = int(job["episodes"])
        horizon = int(job["horizon"])
        run_xai = bool(job.get("run_xai", False))
        max_synth_rows = job.get("max_synth_rows")

        env = IntegratedEnv(
            X_tr, y_tr, X_va, y_va,
            model=model,
            seed=seed,
            horizon=horizon,
            max_synth_rows=max_synth_rows,
            n_jobs=4,
        )

        static_res = evaluate_policy_on_validation_and_test(
            env, None, "static", X_te, y_te, seed=seed
        )
        static_val_f1 = static_res["val_metrics"]["macro_f1"]

        run_dir = out_dir / "runs" / f"{dataset}__{model}__{algorithm}__{mode}__s{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        if mode == "static":
            res = static_res
            train_sec = 0.0
            update_logs = []
            rollout_logs = []
        else:
            cfg = MARLConfig(
                algorithm=algorithm,
                updates=updates,
                episodes_per_update=episodes,
                seed=seed,
            )
            trainer, rollout_logs, update_logs, train_sec = train_algorithm(env, algorithm, cfg, mode=mode)
            torch.save(trainer.state_dict(), run_dir / "checkpoint.pt")
            res = evaluate_policy_on_validation_and_test(
                env, trainer, mode, X_te, y_te,
                seed=seed,
                n_eval_episodes=5,
                static_val_f1=static_val_f1,
            )

            if update_logs:
                pd.DataFrame(update_logs).to_csv(run_dir / "updates.csv", index=False)
            if rollout_logs:
                pd.DataFrame(rollout_logs).to_csv(run_dir / "rollouts.csv", index=False)

            if run_xai and mode == "joint":
                xai_dir = out_dir / "xai" / f"{dataset}__{algorithm}"
                xai_dir.mkdir(parents=True, exist_ok=True)

                full_mask = np.ones(env.F, dtype=bool)
                post_mask = res["mask"]
                pre_snap = compute_audit_snapshot(
                    static_res["clf"], X_va, y_va, mask=full_mask, feature_names=feat_names,
                    label=f"Pre-MARL Static ({dataset})", max_samples=256, seed=seed,
                    metrics=static_res["test_metrics"],
                )
                post_snap = compute_audit_snapshot(
                    res["clf"], X_va, y_va, mask=post_mask, feature_names=feat_names,
                    label=f"Post-{algorithm.upper()} Joint ({dataset})", max_samples=256, seed=seed,
                    metrics=res["test_metrics"],
                )
                local_res = DualRoleXAIExtractor(max_global_samples=256, max_misclassified=128, seed=seed).extract_local_errors(
                    res["clf"], X_va[:, post_mask], y_va, post_mask, threshold=0.5, row_ids=val_row_ids
                )
                plot_shap_summary_beeswarm(pre_snap, xai_dir / "shap_summary_pre.png")
                plot_shap_summary_beeswarm(post_snap, xai_dir / "shap_summary_post.png")
                top_sub_idx = int(np.argmax(post_snap.mean_abs_subspace))
                plot_shap_dependence(post_snap, top_sub_idx, xai_dir / "shap_dependence_top.png")
                plot_decision_boundary_audit(pre_snap, post_snap, xai_dir / "decision_boundary_audit.png")
                export_audit_json(pre_snap, post_snap, local_res, xai_dir / "treeshap_audit_report.json")

                explain_trained_marl_decisions(
                    trainer, env, feat_names, xai_dir,
                    dataset_label=f"{dataset} ({model})",
                    n_rollout_episodes=3,
                    seed=seed,
                )

        mask = res["mask"]
        summary_row = {
            "dataset": dataset,
            "model": model,
            "algorithm": algorithm,
            "mode": mode,
            "seed": seed,
            "target_label": target,
            "n_features_total": int(env.F),
            "n_features_selected": int(mask.sum()),
            "feature_reduction": round(1.0 - float(mask.mean()), 4),
            "n_synth": int(res["n_synth"]),
            "actual_method": res["actual_method"],
            "val_macro_f1": round(float(res["val_metrics"]["macro_f1"]), 4),
            "test_macro_f1": round(float(res["test_metrics"]["macro_f1"]), 4),
            "test_gmean": round(float(res["test_metrics"]["gmean"]), 4),
            "test_pr_auc": round(float(res["test_metrics"]["pr_auc"]), 4),
            "tuned_threshold": round(float(res["tuned_threshold"]), 4),
            "test_macro_f1_tuned": round(float(res["test_metrics_tuned"]["macro_f1"]), 4),
            "test_gmean_tuned": round(float(res["test_metrics_tuned"]["gmean"]), 4),
            "train_seconds": round(float(train_sec), 2),
            "inference_ms": round(float(res["inference_ms"]), 3),
            "static_inference_ms": round(float(static_res["inference_ms"]), 3),
            "inference_speedup": round(float(static_res["inference_ms"] / max(res["inference_ms"], 1e-6)), 3),
            "eval_avg_return": round(float(res["eval_avg_return"]), 4),
            "eval_avg_ep_len": round(float(res["eval_avg_ep_len"]), 2),
            "eval_success_rate": round(float(res["eval_success_rate"]), 4),
            "best_action_summary": res["best_action_summary"],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary_row, indent=2), encoding="utf-8")
        summaries.append(summary_row)
        all_updates.extend(dict(dataset=dataset, model=model, seed=seed, **u) for u in update_logs)
        print(
            f"[{dataset:10s} {idx_j:2d}/{len(jobs)}] {model:8s} | {algorithm:6s} | "
            f"{mode:7s} | s{seed} | F1={summary_row['test_macro_f1']:.4f} (tuned={summary_row['test_macro_f1_tuned']:.4f}) | "
            f"GM={summary_row['test_gmean']:.4f} | AP={summary_row['test_pr_auc']:.4f} | "
            f"Red={summary_row['feature_reduction']*100:4.1f}% | Synth={summary_row['n_synth']:5d} ({summary_row['actual_method']}) | "
            f"{summary_row['train_seconds']:.1f}s",
            flush=True,
        )
        del env
        gc.collect()

    return {"summaries": summaries, "updates": all_updates}


def generate_benchmark_plots(summary_df: pd.DataFrame, updates_df: pd.DataFrame, out_dir: Path) -> None:
    """Create all publication-grade comparison & convergence plots."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    datasets = ["fraud", "healthcare", "network"]
    algo_colors = {"mappo": "#1565c0", "maa2c": "#2e7d32", "madqn": "#d84315", "static": "#616161"}
    algo_labels = {"mappo": "CTDE MAPPO", "maa2c": "CTDE MA-A2C", "madqn": "MA-BDQN (DQN)", "static": "Static Baseline"}

    # 1. Average Cumulative Reward Learning Curves (3 RL algorithms side-by-side)
    lgb_upd = updates_df[(updates_df["model"] == "lightgbm") & (updates_df["mode"] == "joint")]
    if not lgb_upd.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        for ax, ds in zip(axes, datasets):
            sub = lgb_upd[lgb_upd["dataset"] == ds]
            for alg in ("mappo", "maa2c", "madqn"):
                g = sub[sub["algorithm"] == alg].groupby("update")["mean_episode_return"]
                if len(g) == 0:
                    continue
                mean, std = g.mean(), g.std().fillna(0.0)
                ax.plot(mean.index, mean.values, marker="o", ms=3.5, lw=2.0, color=algo_colors[alg], label=algo_labels[alg])
                ax.fill_between(mean.index, mean - std, mean + std, color=algo_colors[alg], alpha=0.16)
            ax.set_title(f"{ds.capitalize()} — Avg Cumulative Reward", fontweight="bold")
            ax.set_xlabel("Training Update")
            ax.set_ylabel("Mean Episode Return")
            ax.grid(alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8.5)
        fig.suptitle("RL Convergence Comparison: Average Cumulative Reward (LightGBM, Mean ± Std Across Seeds)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "rl_reward_convergence.png", dpi=160)
        plt.close(fig)

        # 2. Value / TD Loss Convergence Curves
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        for ax, ds in zip(axes, datasets):
            sub = lgb_upd[lgb_upd["dataset"] == ds]
            for alg in ("mappo", "maa2c", "madqn"):
                g = sub[sub["algorithm"] == alg].groupby("update")["value_loss"]
                if len(g) == 0:
                    continue
                mean, std = g.mean(), g.std().fillna(0.0)
                ax.plot(mean.index, mean.values, marker="s", ms=3.5, lw=2.0, color=algo_colors[alg], label=algo_labels[alg])
                ax.fill_between(mean.index, np.maximum(0, mean - std), mean + std, color=algo_colors[alg], alpha=0.16)
            ax.set_title(f"{ds.capitalize()} — Value / TD Loss", fontweight="bold")
            ax.set_xlabel("Training Update")
            ax.set_ylabel("Critic MSE / Huber TD Loss")
            ax.grid(alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8.5)
        fig.suptitle("Convergence Analysis: Critic MSE (MAPPO/MA-A2C) & Huber TD Loss (MA-BDQN)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "rl_loss_convergence.png", dpi=160)
        plt.close(fig)

    # 3. Head-to-Head RL Algorithm Performance Comparison (Static vs MAPPO vs MA-A2C vs MA-BDQN)
    lgb_cmp = summary_df[(summary_df["model"] == "lightgbm") & (summary_df["mode"].isin(["static", "joint"]))]
    if not lgb_cmp.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
        metrics = [("test_macro_f1", "Macro-F1"), ("test_gmean", "G-Mean"), ("test_pr_auc", "PR-AUC"), ("feature_reduction", "Feat. Red.")]
        order_algs = ["static", "mappo", "maa2c", "madqn"]
        x = np.arange(len(metrics))
        width = 0.19
        for ax, ds in zip(axes, datasets):
            sub = lgb_cmp[lgb_cmp["dataset"] == ds]
            for idx, alg in enumerate(order_algs):
                rows = sub[sub["mode"] == "static"] if alg == "static" else sub[(sub["algorithm"] == alg) & (sub["mode"] == "joint")]
                if rows.empty:
                    continue
                means = [rows[m[0]].mean() for m in metrics]
                stds = [rows[m[0]].std() if len(rows) > 1 else 0.0 for m in metrics]
                ax.bar(x + (idx - 1.5) * width, means, width, yerr=stds, capsize=2.5,
                       color=algo_colors[alg], alpha=0.88, label=algo_labels[alg])
            ax.set_xticks(x)
            ax.set_xticklabels([m[1] for m in metrics], fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_title(f"{ds.capitalize()} (Held-out Test)", fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].set_ylabel("Score / Fraction")
        axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
        fig.suptitle("Multi-Algorithm Benchmark: Static vs CTDE MAPPO vs CTDE MA-A2C vs MA-BDQN (LightGBM)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "rl_algorithm_comparison.png", dpi=160)
        plt.close(fig)

    # 4. Ablation Study (Static vs FS-only vs DA-only vs Joint for MAPPO)
    abl = summary_df[(summary_df["model"] == "lightgbm") & (summary_df["algorithm"].isin(["static", "mappo"]))]
    if not abl.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        modes = ["static", "fs_only", "da_only", "joint"]
        mode_colors = {"static": "#616161", "fs_only": "#00838f", "da_only": "#ef6c00", "joint": "#1565c0"}
        metrics = [("test_macro_f1", "Macro-F1"), ("test_gmean", "G-Mean"), ("test_pr_auc", "PR-AUC"), ("feature_reduction", "Feat. Red.")]
        x = np.arange(len(metrics))
        width = 0.19
        for ax, ds in zip(axes, datasets):
            sub = abl[abl["dataset"] == ds]
            for idx, m_name in enumerate(modes):
                rows = sub[sub["mode"] == m_name]
                if rows.empty:
                    continue
                means = [rows[m[0]].mean() for m in metrics]
                ax.bar(x + (idx - 1.5) * width, means, width, color=mode_colors[m_name], alpha=0.88, label=m_name.replace("_", "-").upper())
            ax.set_xticks(x)
            ax.set_xticklabels([m[1] for m in metrics], fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_title(f"{ds.capitalize()} Ablation (CTDE MAPPO)", fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].set_ylabel("Score / Fraction")
        axes[0].legend(frameon=False, fontsize=8.5)
        fig.suptitle("Component Ablation Study: Static vs FS-Only vs DA-Only vs Joint MARL", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "ablation_study.png", dpi=160)
        plt.close(fig)

    # 5. Execution Time & Inference Speedup Plot
    joint_lgb = summary_df[(summary_df["model"] == "lightgbm") & (summary_df["mode"] == "joint")]
    if not joint_lgb.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
        x = np.arange(len(datasets))
        width = 0.24
        for idx, alg in enumerate(("mappo", "maa2c", "madqn")):
            times = [joint_lgb[(joint_lgb["dataset"] == ds) & (joint_lgb["algorithm"] == alg)]["train_seconds"].mean() for ds in datasets]
            speedups = [joint_lgb[(joint_lgb["dataset"] == ds) & (joint_lgb["algorithm"] == alg)]["inference_speedup"].mean() for ds in datasets]
            axes[0].bar(x + (idx - 1) * width, times, width, color=algo_colors[alg], alpha=0.88, label=algo_labels[alg])
            axes[1].bar(x + (idx - 1) * width, speedups, width, color=algo_colors[alg], alpha=0.88, label=algo_labels[alg])
        axes[0].set_xticks(x); axes[0].set_xticklabels([d.capitalize() for d in datasets])
        axes[0].set_ylabel("Wall-Clock Training Time (s)"); axes[0].set_title("RL Training Execution Time", fontweight="bold")
        axes[0].legend(frameon=False, fontsize=8.5); axes[0].grid(axis="y", alpha=0.25)
        axes[1].set_xticks(x); axes[1].set_xticklabels([d.capitalize() for d in datasets])
        axes[1].axhline(1.0, color="#333", ls="--", lw=1.0)
        axes[1].set_ylabel("Inference Speedup vs Full-Feature Static (x)"); axes[1].set_title("Downstream Inference Speedup from Feature Pruning", fontweight="bold")
        axes[1].grid(axis="y", alpha=0.25)
        for ax in axes:
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.suptitle("Computational Efficiency & Resource Utilization Across RL Algorithms", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "execution_time_and_speedup.png", dpi=160)
        plt.close(fig)

    # 6. LightGBM vs XGBoost Cross-Check
    xgb_rows = summary_df[(summary_df["model"] == "xgboost") & (summary_df["mode"] == "joint")]
    if not xgb_rows.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
        x = np.arange(3)
        width = 0.34
        for ax, ds in zip(axes, datasets):
            lgb_f1 = [summary_df[(summary_df["dataset"] == ds) & (summary_df["model"] == "lightgbm") & (summary_df["algorithm"] == a) & (summary_df["mode"] == "joint")]["test_macro_f1"].mean() for a in ("mappo", "maa2c", "madqn")]
            xgb_f1 = [xgb_rows[(xgb_rows["dataset"] == ds) & (xgb_rows["algorithm"] == a)]["test_macro_f1"].mean() for a in ("mappo", "maa2c", "madqn")]
            ax.bar(x - width / 2, lgb_f1, width, label="LightGBM", color="#1565c0", alpha=0.88)
            ax.bar(x + width / 2, xgb_f1, width, label="XGBoost", color="#00897b", alpha=0.88)
            ax.set_xticks(x); ax.set_xticklabels(["MAPPO", "MA-A2C", "MA-BDQN"])
            ax.set_ylim(0, 1.05); ax.set_title(f"{ds.capitalize()} — Test Macro-F1", fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        axes[0].set_ylabel("Test Macro-F1"); axes[0].legend(frameon=False)
        fig.suptitle("Downstream Classifier Cross-Check: LightGBM vs XGBoost Under Joint MARL", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "xgboost_vs_lightgbm.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-algorithm MARL + 4-method XAI benchmark.")
    parser.add_argument("--output", default=str(ROOT / "results" / "final_benchmark"))
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-synth", type=int, default=30000, help="Cap synthetic rows per step to prevent runaway memory/noise overhead")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = ["fraud", "healthcare", "network"]

    jobs: list[dict[str, Any]] = []
    # 1) Primary multi-seed comparison on LightGBM: Static + 3 RL algorithms (Joint) across 3 seeds
    for ds in datasets:
        for seed in args.seeds:
            jobs.append(dict(dataset=ds, model="lightgbm", algorithm="static", mode="static", seed=seed,
                             updates=args.updates, episodes=args.episodes, horizon=args.horizon,
                             out_dir=str(out_dir), max_synth_rows=args.max_synth))
            for alg in ("mappo", "maa2c", "madqn"):
                jobs.append(dict(dataset=ds, model="lightgbm", algorithm=alg, mode="joint", seed=seed,
                                 updates=args.updates, episodes=args.episodes, horizon=args.horizon,
                                 out_dir=str(out_dir), run_xai=(seed == args.seeds[0]),
                                 max_synth_rows=args.max_synth))
        # 2) Ablation modes (fs_only, da_only) for primary seed (MAPPO)
        for mode in ("fs_only", "da_only"):
            jobs.append(dict(dataset=ds, model="lightgbm", algorithm="mappo", mode=mode, seed=args.seeds[0],
                             updates=args.updates, episodes=args.episodes, horizon=args.horizon,
                             out_dir=str(out_dir), max_synth_rows=args.max_synth))
        # 3) Real-data XGBoost cross-check across all 3 RL algorithms (primary seed)
        jobs.append(dict(dataset=ds, model="xgboost", algorithm="static", mode="static", seed=args.seeds[0],
                         updates=args.updates, episodes=args.episodes, horizon=args.horizon,
                         out_dir=str(out_dir), max_synth_rows=args.max_synth))
        for alg in ("mappo", "maa2c", "madqn"):
            jobs.append(dict(dataset=ds, model="xgboost", algorithm=alg, mode="joint", seed=args.seeds[0],
                             updates=args.updates, episodes=args.episodes, horizon=args.horizon,
                             out_dir=str(out_dir), max_synth_rows=args.max_synth))

    bundles = [
        {"dataset": ds, "jobs": [j for j in jobs if j["dataset"] == ds], "out_dir": str(out_dir)}
        for ds in datasets
    ]
    n_workers = min(int(args.workers), len(bundles))
    print(f"Launching {len(jobs)} benchmark jobs across {len(bundles)} datasets ({n_workers} dataset workers)...", flush=True)
    t_start = time.perf_counter()
    summaries: list[dict] = []
    all_updates: list[dict] = []

    if n_workers <= 1:
        for b in bundles:
            out_b = _run_dataset_bundle(b)
            summaries.extend(out_b["summaries"])
            all_updates.extend(out_b["updates"])
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_dataset_bundle, b) for b in bundles]
            for fut in as_completed(futs):
                out_b = fut.result()
                summaries.extend(out_b["summaries"])
                all_updates.extend(out_b["updates"])

    summary_df = pd.DataFrame(summaries).sort_values(["dataset", "model", "algorithm", "mode", "seed"])
    updates_df = pd.DataFrame(all_updates)
    summary_df.to_csv(out_dir / "benchmark_summary_raw.csv", index=False)
    updates_df.to_csv(out_dir / "training_curves.csv", index=False)

    # Aggregated mean +/- std table across seeds
    agg_cols = [
        "test_macro_f1", "test_gmean", "test_pr_auc", "test_macro_f1_tuned", "test_gmean_tuned",
        "feature_reduction", "n_features_selected", "n_synth", "eval_avg_return",
        "eval_avg_ep_len", "eval_success_rate", "train_seconds", "inference_speedup",
    ]
    agg = (
        summary_df.groupby(["dataset", "model", "algorithm", "mode"], as_index=False)[agg_cols]
        .agg(["mean", "std"])
    )
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns.to_flat_index()]
    agg.to_csv(out_dir / "benchmark_summary_aggregated.csv", index=False)

    generate_benchmark_plots(summary_df, updates_df, out_dir)
    total_s = time.perf_counter() - t_start
    print(f"\nBenchmark complete in {total_s:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
