"""One-command Working Demonstration of the Integrated MARL + XAI System.

Demonstrates all required components for Phase 2 & Phase 3 live evaluation:
  1. Multi-Agent System: Agent 1 (pi_FS) and Agent 2 (pi_DA) cooperating in JointFSDAEnv
  2. Three RL Techniques: CTDE MAPPO, CTDE MA-A2C, and Multi-Agent Branching Double DQN
  3. Evaluation Methods: Average cumulative reward, convergence loss, success rate,
     Macro-F1, G-Mean, PR-AUC, feature reduction %, and execution time
  4. Four XAI Methods explaining BOTH the classifier AND actual RL agent decisions:
     - Method 1: TreeSHAP (global & local misclassified attributions)
     - Method 2: LIME Tabular explanations of pi_DA & pi_FS decisions
     - Method 3: Integrated Gradients saliency on PyTorch policy networks
     - Method 4: Counterfactual explanations & Surrogate IF-THEN rule trees

Usage:
    # Fast live demo (~15s on synthetic imbalanced benchmark):
    python scripts/run_demo.py

    # Live demo on one of the real curated datasets (fraud / healthcare / network):
    python scripts/run_demo.py --dataset fraud --updates 4 --episodes 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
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

from algorithms import MARLConfig, train_algorithm
from integration import DA, FS, IntegratedEnv, compute_metrics
from train_marl import data as load_demo_or_real
from xai_shap.bridges import load_baselines_bundle, prepare_binary_env_data
from xai_shap.policy_xai import explain_trained_marl_decisions, format_da_action_label


def _banner(text: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {text}\n{line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live end-to-end demo of Joint FS+DA MARL & Multi-Method XAI.")
    parser.add_argument("--dataset", choices=["demo", "fraud", "healthcare", "network"], default="demo")
    parser.add_argument("--model", choices=["lightgbm", "xgboost"], default="lightgbm")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(ROOT / "results" / "live_demo"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    _banner(f"JOINT FS+DA MULTI-AGENT RL & XAI LIVE DEMO (dataset={args.dataset}, model={args.model})")

    if args.dataset == "demo":
        X_tr, y_tr, X_va, y_va, X_te, y_te, _ = load_demo_or_real("demo", args.seed)
        feat_names = [f"feat_{i:02d}" for i in range(X_tr.shape[1])]
    else:
        bundle = load_baselines_bundle(ROOT / "data" / "processed" / args.dataset)
        X_tr, y_tr, X_va, y_va = prepare_binary_env_data(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
        labels, counts = np.unique(bundle.y_train, return_counts=True)
        target = 1 if (set(labels.tolist()) == {0, 1} and (bundle.y_train == 1).sum() < (bundle.y_train == 0).sum()) else int(labels[np.argmin(counts)])
        X_te = np.nan_to_num(np.asarray(bundle.X_test, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_te = (bundle.y_test == target).astype(int)
        feat_names = bundle.feature_names

    print(f"Train shape: {X_tr.shape} (minority={(y_tr == 1).sum()}, ratio={(y_tr == 1).mean():.4f})")
    print(f"Val shape  : {X_va.shape} | Test shape: {X_te.shape}")

    # 1. Static Baseline
    env0 = IntegratedEnv(X_tr, y_tr, X_va, y_va, model=args.model, seed=args.seed, horizon=args.horizon, max_synth_rows=20000)
    env0.reset(seed=args.seed)
    p_static = env0.classifier.predict_proba(X_te)[:, 1]
    m_static = compute_metrics(y_te, (p_static >= 0.5).astype(int), p_static)
    print(
        f"\n[Static Baseline] Features: {env0.F}/{env0.F} (0.0% pruned) | "
        f"Test Macro-F1={m_static['macro_f1']:.4f} | G-Mean={m_static['gmean']:.4f} | PR-AUC={m_static['pr_auc']:.4f}"
    )

    # 2. Train and Compare All 3 RL Algorithms
    _banner("STEP 1: TRAINING & COMPARING 3 MULTI-AGENT RL ALGORITHMS (MAPPO vs MA-A2C vs MA-BDQN)")
    trained = {}
    results_table = []
    for alg in ("mappo", "maa2c", "madqn"):
        env = IntegratedEnv(X_tr, y_tr, X_va, y_va, model=args.model, seed=args.seed, horizon=args.horizon, max_synth_rows=20000)
        cfg = MARLConfig(algorithm=alg, updates=args.updates, episodes_per_update=args.episodes, seed=args.seed)
        trainer, traces, updates, elapsed = train_algorithm(env, alg, cfg, mode="joint")
        trainer.eval_mode()

        # Evaluate greedy + 2 stochastic rollouts on validation, score best once on test
        best = None
        for ep in range(3):
            obs, _ = env.reset(seed=args.seed + 1000 + ep)
            while env.agents:
                act, _, aid, *_ = trainer.action(obs, deterministic=(ep == 0))
                obs, rew, _, _, info = env.step(act)
                key = (float(env.last["macro_f1"]), float(env.last["gmean"]), -int(env.mask.sum()))
                if best is None or key > best[0]:
                    best = (key, env.classifier, env.mask.copy(), int(env.n_synth), env.team_augmenter.actual_method, format_da_action_label(trainer.space.decode(int(aid))))
        _, clf, mask, n_synth, actual_m, act_str = best
        p = clf.predict_proba(X_te[:, mask])[:, 1]
        m = compute_metrics(y_te, (p >= 0.5).astype(int), p)
        row = {
            "algorithm": alg.upper(),
            "macro_f1": round(m["macro_f1"], 4),
            "gmean": round(m["gmean"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "feat_kept": f"{int(mask.sum())}/{env.F}",
            "feat_red_pct": round(100.0 * (1.0 - mask.mean()), 1),
            "n_synth": n_synth,
            "method": actual_m,
            "avg_return": round(updates[-1]["mean_episode_return"], 4),
            "train_sec": round(elapsed, 2),
        }
        results_table.append(row)
        trained[alg] = (trainer, env)
        print(
            f"  {alg.upper():6s} | F1={row['macro_f1']:.4f} | G-Mean={row['gmean']:.4f} | PR-AUC={row['pr_auc']:.4f} | "
            f"Pruned={row['feat_red_pct']:4.1f}% ({row['feat_kept']}) | Synth={n_synth:5d} ({actual_m}) | "
            f"Last Return={row['avg_return']:+.4f} | Time={row['train_sec']:.1f}s"
        )

    # 3. Live Step-by-Step Multi-Agent Interaction Trace (CTDE MAPPO)
    _banner("STEP 2: MULTI-AGENT INTERACTION TRACE (Agent 1 pi_FS -> Agent 2 pi_DA Handshake)")
    trainer_mappo, env_mappo = trained["mappo"]
    obs, _ = env_mappo.reset(seed=args.seed + 77)
    while env_mappo.agents:
        act, mask, aid, *_ = trainer_mappo.action(obs, deterministic=True)
        obs, rew, term, trunc, info = env_mappo.step(act)
        inf = info[FS]
        da_lbl = format_da_action_label(trainer_mappo.space.decode(int(aid)))
        print(
            f"  Step t={inf['t']}: Agent 1 kept {inf['n_features']:2d}/{env_mappo.F} ({inf['feature_reduction']*100:4.1f}% pruned) "
            f"-> Agent 2 applied [{da_lbl}] (actual={env_mappo.team_augmenter.actual_method}, +{inf['n_synth']} rows) "
            f"-> Val F1={inf['macro_f1']:.4f}, G-Mean={inf['gmean']:.4f}, Reward={inf['reward']:+.4f}"
        )

    # 4. Multi-Method XAI Explanations of Actual Agent Decisions
    _banner("STEP 3: MULTI-METHOD XAI EXPLANATIONS OF ACTUAL AGENT DECISIONS")
    xai_report = explain_trained_marl_decisions(
        trainer_mappo, env_mappo, feat_names, out_dir / "xai",
        dataset_label=f"{args.dataset} ({args.model})", n_rollout_episodes=2, seed=args.seed,
    )
    print("  [Method 1 — TreeSHAP] Active inside IntegratedEnv (Global SHAP -> Agent 1, Local Error SHAP -> Agent 2).")
    print(f"  [Method 2 — LIME (Agent 2)] {xai_report['method_2_lime']['da_agent']['summary_text']}")
    print(f"  [Method 2 — LIME (Agent 1)] {xai_report['method_2_lime']['fs_agent_kept']['summary_text']}")
    top_ig = xai_report["method_3_integrated_gradients_saliency"]["da_agent"]["top_drivers"][:3]
    print("  [Method 3 — Integrated Gradients (Agent 2 top state drivers)] " +
          ", ".join(f"{d['feature']}={d['state_value']} (IG={d['attribution']:+.4f})" for d in top_ig))
    print(f"  [Method 4A — Counterfactual (Agent 2)] {xai_report['method_4_counterfactuals']['da_agent']['summary_text']}")
    print(f"  [Method 4A — Counterfactual (Agent 1)] {xai_report['method_4_counterfactuals']['fs_agent_pruned']['summary_text']}")
    print(
        f"  [Method 4B — Rule-Based Surrogate Fidelity] "
        f"Agent 1 (pi_FS)={xai_report['method_4_surrogate_rules']['fs_agent']['fidelity']*100:.1f}%, "
        f"Agent 2 (pi_DA)={xai_report['method_4_surrogate_rules']['da_agent']['fidelity']*100:.1f}%"
    )
    print(f"\nDemo artifacts saved under: {out_dir}")
    (out_dir / "demo_summary.json").write_text(
        json.dumps({"static": m_static, "rl_comparison": results_table, "xai_panel": xai_report["panel_plot"]}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
