#!/usr/bin/env python
"""End-to-end Agent 1 (``pi_FS``) run and report.

Pipeline::

    data -> correlation redundancy matrix -> SHAP/gain importance wiring
         -> pi_FS policy -> JointFSDAEnv steps -> results/

Writes ``results/agent1_fs_report.json``, ``results/feature_selection_trace.csv``
and ``results/pi_fs_selection.png``. Works with the demo splits (no downloads)
or Saeed's curated ``data/processed/<dataset>/arrays.npz``.

Usage::

    python scripts/run_agent1_fs.py                          # demo data, heuristic
    python scripts/run_agent1_fs.py --data data/processed/fraud
    python scripts/run_agent1_fs.py --train --episodes 15    # torch pi_FS actor
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve()
COMPONENT = SCRIPT.parents[1]
REPO = SCRIPT.parents[3]
for path in (COMPONENT / "src", REPO / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agent1_fs import (  # noqa: E402
    TORCH_AVAILABLE,
    FeatureObservationBuilder,
    FeatureSelectionAgent,
    HeuristicFeaturePolicy,
    ImportanceWiring,
    RedundancyAnalyzer,
    build_policy,
    resolve_importance_provider,
    run_episode,
)
from agent1_fs.agent import FS_AGENT, default_da_action  # noqa: E402


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def load_splits(data_arg: str, seed: int, n_demo: int):
    """Return ``(X_train, y_train, X_val, y_val, feature_names, source)``."""
    if data_arg == "demo":
        from joint_fsda_env import make_demo_data

        X_tr, y_tr, X_va, y_va = make_demo_data(n=n_demo, seed=seed, n_features=20)
        return X_tr, y_tr, X_va, y_va, [f"f{i}" for i in range(X_tr.shape[1])], "demo"

    pdir = Path(data_arg)
    if pdir.is_file():
        pdir = pdir.parent
    arrays = np.load(pdir / "arrays.npz")
    schema_path = pdir / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}

    X_tr = np.nan_to_num(arrays["train_X"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X_va = np.nan_to_num(arrays["val_X"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = arrays["train_y"].astype(int).reshape(-1)
    y_va = arrays["val_y"].astype(int).reshape(-1)

    classes, counts = np.unique(y_tr, return_counts=True)
    if not (set(classes.tolist()) == {0, 1} and 0 < (y_tr == 1).sum() < (y_tr == 0).sum()):
        target = int(classes[np.argmin(counts)])          # rarest class -> minority 1
        y_tr = (y_tr == target).astype(int)
        y_va = (y_va == target).astype(int)

    names = list(schema.get("feature_names") or [f"f{i}" for i in range(X_tr.shape[1])])
    if len(names) != X_tr.shape[1]:
        names = [f"f{i}" for i in range(X_tr.shape[1])]
    return X_tr, y_tr, X_va, y_va, names, str(pdir)


def save_figure(path: Path, history: list[dict], trace: list[dict], importance: np.ndarray,
                mask: np.ndarray, title: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if history:
        ep = [h["episode"] for h in history]
        axes[0].plot(ep, [h["return"] for h in history], marker="o", label="episode return")
        axes[0].plot(ep, [h["final_f1"] for h in history], marker="s", label="final macro-F1")
        axes[0].set_xlabel("episode")
        axes[0].set_ylabel("value")
        axes[0].legend()
        axes[0].set_title("pi_FS training")
    else:
        if trace:
            axes[0].plot([t["t"] for t in trace], [t["macro_f1"] for t in trace], marker="o",
                         label="macro-F1")
            axes[0].step([t["t"] for t in trace], [t["n_selected"] / max(len(mask), 1) for t in trace],
                         where="mid", label="selected fraction")
            axes[0].legend()
        axes[0].set_xlabel("step")
        axes[0].set_title("rollout (heuristic policy)")

    order = np.argsort(-importance)
    axes[1].bar(range(len(importance)), importance[order], color=np.where(mask[order], "#2a7", "#bbb"))
    axes[1].set_xlabel("feature (sorted by global importance)")
    axes[1].set_ylabel("normalised importance")
    axes[1].set_title(f"selected (green) = {int(mask.sum())}/{len(mask)}")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent 1 (pi_FS) end-to-end run")
    parser.add_argument("--data", default="demo", help="'demo' or data/processed/<dataset>")
    parser.add_argument("--episodes", type=int, default=12, help="REINFORCE episodes")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demo-rows", type=int, default=1200)
    parser.add_argument("--keep-fraction", type=float, default=0.6)
    parser.add_argument("--min-keep-fraction", type=float, default=0.4,
                        help="project target: keep >= 40%% of features (<= 60%% reduction)")
    parser.add_argument("--max-keep-fraction", type=float, default=0.7,
                        help="project target: keep <= 70%% of features (>= 30%% reduction)")
    parser.add_argument("--redundancy-threshold", type=float, default=0.9)
    parser.add_argument("--importance", default="auto", choices=["auto", "shap", "gain"])
    parser.add_argument("--train", action="store_true", help="train the torch pi_FS actor")
    parser.add_argument("--out", default=str(COMPONENT / "results"))
    args = parser.parse_args(argv)

    from joint_fsda_env import FS, JointFSDAEnv

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    X_tr, y_tr, X_va, y_va, names, source = load_splits(args.data, args.seed, args.demo_rows)

    # 1) redundancy matrix + pruning view (Days 4-5)
    analyzer = RedundancyAnalyzer(threshold=args.redundancy_threshold, feature_names=names).fit(X_tr)

    # 2) importance wiring (global SHAP when installed, gain fallback otherwise)
    wiring = ImportanceWiring(resolve_importance_provider(args.importance))
    env = JointFSDAEnv(X_tr, y_tr, X_va, y_va, horizon=args.horizon,
                       importance_provider=wiring.subvector, seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    builder = FeatureObservationBuilder(env.redundancy)
    builder.validate(obs[FS_AGENT])
    assert fs_dim_ok(env.F, obs[FS_AGENT]), "observation width mismatch"

    # Full-feature reference: importance profile and classifier metrics before any pruning.
    baseline_importance = np.asarray(env.last["importance"], dtype=np.float64).copy()
    baseline_metrics = {k: float(env.last[k]) for k in ("macro_f1", "gmean", "pr_auc")}

    da_action = default_da_action()
    min_keep = max(1, int(np.ceil(args.min_keep_fraction * env.F)))
    max_keep = max(min_keep, int(round(args.max_keep_fraction * env.F)))

    # Reference 1: full features + the same DA action, i.e. no feature selection.
    _, _, _, _, full_da_info = env.step(
        {FS_AGENT: np.ones(env.F, np.int8), "da_agent": da_action})
    da_only = {k: float(full_da_info[FS_AGENT][k])
               for k in ("macro_f1", "gmean", "pr_auc", "d_syn")}
    da_only["n_synth"] = int(full_da_info[FS_AGENT]["n_synth"])
    obs, _ = env.reset(seed=args.seed)

    report: dict = {
        "component": "feature/agent1-fs",
        "owner": "Shehab Hossam El-Din Helmy Mohamed (931230153)",
        "data_source": source,
        "n_features": int(env.F),
        "class_balance_train": {
            "majority": int((y_tr == 0).sum()), "minority": int((y_tr == 1).sum())},
        "observation_dim": int(obs[FS_AGENT].size),
        "action_dim": int(env.action_space(FS).shape[0]),
        "importance_backend": wiring.backend,
        "baseline_full_features": baseline_metrics,
        "full_features_with_da": da_only,
        "keep_band": {"min": min_keep, "max": max_keep,
                      "min_reduction": 1.0 - max_keep / env.F,
                      "max_reduction": 1.0 - min_keep / env.F},
        "redundancy": analyzer.describe(top_k=8),
    }

    # 3) heuristic pi_FS policy (deterministic reference)
    heuristic = HeuristicFeaturePolicy(keep_fraction=args.keep_fraction, redundancy_weight=1.0)
    agent = FeatureSelectionAgent(heuristic, env.F, min_features=min_keep,
                                  max_features=max_keep, feature_names=names,
                                  seed=args.seed)
    heuristic_res = run_episode(env, agent, seed=args.seed, explore=False, da_action=da_action)
    heuristic_mask = agent.mask.copy()
    report["heuristic"] = {
        "policy": "HeuristicFeaturePolicy",
        **{k: v for k, v in heuristic_res.items() if k != "trace"},
        "subspace": agent.projection.report(X_tr, importance=baseline_importance),
        "prunable_redundant_features": analyzer.pruning_candidates(
            baseline_importance, mask=np.ones(env.F, bool)),
    }

    history: list[dict] = []
    final_mask = heuristic_mask
    policy_label = "heuristic"
    selected_trace = heuristic_res["trace"]

    # 4) torch pi_FS actor (optional): train + greedy roll-out
    if args.train and TORCH_AVAILABLE:
        from agent1_fs.training import greedy_mask, train_reinforce

        actor = build_policy("torch", hidden=64, feature_dim=32, seed=args.seed)
        actor_agent = FeatureSelectionAgent(actor, env.F, min_features=min_keep,
                                            max_features=max_keep, feature_names=names,
                                            seed=args.seed)
        trained = train_reinforce(env, actor, episodes=args.episodes, seed=args.seed,
                                  da_action=da_action, space=actor_agent.space)
        history = trained["history"]
        actor_res = run_episode(env, actor_agent, seed=args.seed + 1, explore=False,
                                da_action=da_action)
        final_mask = actor_agent.mask.copy()
        policy_label = "torch_actor"
        selected_trace = actor_res["trace"]
        report["torch_actor"] = {
            "trained": True,
            "episodes": args.episodes,
            "history": history,
            "greedy_mask": trained["mask"].astype(int).tolist(),
            "subspace": actor_agent.projection.report(X_tr, importance=baseline_importance),
            "rollout": {k: v for k, v in actor_res.items() if k != "trace"},
        }
    elif args.train:
        report["torch_actor"] = {"trained": False, "reason": "PyTorch not installed"}

    # 5) artefacts
    report["selected"] = {
        "policy": policy_label,
        "mask": final_mask.astype(int).tolist(),
        "names": [names[i] for i in np.flatnonzero(final_mask)],
        "n_selected": int(final_mask.sum()),
        "feature_reduction": 1.0 - float(final_mask.sum()) / env.F,
        "macro_f1": float(env.last["macro_f1"]),
        "gmean": float(env.last["gmean"]),
        "pr_auc": float(env.last["pr_auc"]),
        "retained_baseline_importance": float(baseline_importance[final_mask].sum()),
    }
    report["selected"]["delta_vs_baseline"] = {
        key: report["selected"][key] - baseline_metrics[key]
        for key in ("macro_f1", "gmean", "pr_auc")
    }
    report["elapsed_seconds"] = round(time.time() - started, 2)

    (out_dir / "agent1_fs_report.json").write_text(
        json.dumps(_jsonable(report), indent=2), encoding="utf-8")

    with (out_dir / "feature_selection_trace.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "n_selected", "feature_reduction", "macro_f1", "gmean",
                         "pr_auc", "reward", "n_activated", "n_pruned"])
        for row in selected_trace:
            writer.writerow([row.get("t"), row.get("n_selected"), row.get("feature_reduction"),
                             row.get("macro_f1"), row.get("gmean"), row.get("pr_auc"),
                             row.get("reward"), row.get("n_activated", 0), row.get("n_pruned", 0)])

    plotted = save_figure(out_dir / "pi_fs_selection.png", history, heuristic_res["trace"],
                          baseline_importance, final_mask,
                          f"pi_FS feature selection — {source} (F={env.F})")

    print(f"data              : {source}  (F={env.F}, obs={obs[FS_AGENT].size}, action={env.action_space(FS).shape[0]})")
    print(f"importance backend: {wiring.backend}")
    print(f"redundancy groups : {len(analyzer.groups_)} (threshold {analyzer.threshold})")
    print(f"full-feature ref  : macro-F1={baseline_metrics['macro_f1']:.4f} "
          f"G-Mean={baseline_metrics['gmean']:.4f} PR-AUC={baseline_metrics['pr_auc']:.4f}")
    print(f"full feat + DA    : macro-F1={da_only['macro_f1']:.4f} "
          f"G-Mean={da_only['gmean']:.4f} PR-AUC={da_only['pr_auc']:.4f} "
          f"(n_synth={da_only['n_synth']})")
    print(f"feature band      : keep {min_keep}..{max_keep} of {env.F} "
          f"({100 * (1 - max_keep / env.F):.0f}-{100 * (1 - min_keep / env.F):.0f}% reduction)")
    print(f"heuristic mask    : {int(heuristic_mask.sum())}/{env.F} features, "
          f"reduction {100 * (1 - heuristic_mask.sum() / env.F):.1f}%")
    print(f"heuristic metrics : macro-F1={report['heuristic'].get('macro_f1'):.4f} "
          f"G-Mean={report['heuristic'].get('gmean'):.4f} PR-AUC={report['heuristic'].get('pr_auc'):.4f}")
    if args.train and TORCH_AVAILABLE:
        last = history[-1]
        print(f"torch actor       : {len(history)} episodes, last return {last['return']:.3f}, "
              f"mask {int(final_mask.sum())}/{env.F} "
              f"(reduction {100 * (1 - final_mask.sum() / env.F):.1f}%)")
        print(f"torch metrics     : macro-F1={report['selected']['macro_f1']:.4f} "
              f"G-Mean={report['selected']['gmean']:.4f} "
              f"PR-AUC={report['selected']['pr_auc']:.4f} "
              f"retained-SHAP={100 * report['selected']['retained_baseline_importance']:.1f}%")
    print(f"artefacts         : {out_dir/'agent1_fs_report.json'}, "
          f"{out_dir/'feature_selection_trace.csv'}"
          + (f", {out_dir/'pi_fs_selection.png'}" if plotted else ""))
    return 0


def fs_dim_ok(n_features: int, obs: np.ndarray) -> bool:
    return obs.size == 3 * n_features + 4


if __name__ == "__main__":
    raise SystemExit(main())
