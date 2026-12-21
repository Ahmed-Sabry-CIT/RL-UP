"""Validation-only candidate selection from saved MAPPO policies; no PPO updates."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_marl import data, write_csv, IntegratedEnv, Trainer, Config, compute_metrics
from integration import FS, DA
from plot_results import plot


def rank(metrics, mask):
    return (float(metrics["macro_f1"]), float(metrics["gmean"]), -int(mask.sum()))


def action_json(actions):
    return {"mask": actions[FS].tolist(), "method": int(actions[DA]["method"]),
            "ratio": float(actions[DA]["ratio"][0]), "cluster": int(actions[DA]["cluster"])}


def run(args):
    torch.set_num_threads(1)
    source = Path(args.checkpoints)
    config = json.loads((source / "run_config.json").read_text())
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if args.episodes < 1:
        raise ValueError("episodes must be >= 1")
    dataset, model, seed = (config[k] for k in ("dataset", "model", "seed"))
    X, y, Xv, yv, Xt, yt, target = data(dataset, seed)
    out.mkdir(parents=True)
    rows, candidates, selections = [], [], {}
    # Candidate budget is identical across all trained modes. No test scores
    # are computed until validation selection has finished for every mode.
    selected = {}
    for mode in ("static", "fs_only", "da_only", "joint"):
        env = IntegratedEnv(X, y, Xv, yv, model=model, seed=seed,
                            horizon=int(config["horizon"]))
        best = None
        if mode == "static":
            env.reset(seed=seed + 20000)
            best = (rank(env.last, env.mask), env.classifier, env.mask.copy(),
                    env.n_synth, dict(env.last), {"episode": 0, "actions": []})
        else:
            checkpoint = torch.load(source / f"{mode}.pt", map_location="cpu", weights_only=True)
            trainer = Trainer(env, Config(**checkpoint["config"]), mode)
            for name in ("fs", "da", "critic"):
                network = getattr(trainer, name)
                network.load_state_dict(checkpoint[name])
                network.eval()
            for episode in range(args.episodes + 1):
                ep_seed = seed + 20000 + episode
                torch.manual_seed(ep_seed)
                obs, _ = env.reset(seed=ep_seed)
                history = []
                while env.agents:
                    actions, *_ = trainer.action(obs, deterministic=(episode == 0))
                    history.append(action_json(actions))
                    obs, _, _, _, infos = env.step(actions)
                    metrics = env.last
                    key = rank(metrics, env.mask)
                    candidate = dict(mode=mode, episode=episode, seed=ep_seed,
                                     deterministic=episode == 0, step=env.t,
                                     val_macro_f1=metrics["macro_f1"], val_gmean=metrics["gmean"],
                                     val_pr_auc=metrics["pr_auc"], n_features=int(env.mask.sum()),
                                     feature_reduction=1-float(env.mask.mean()), n_synth=env.n_synth,
                                     actual_method=env.team_augmenter.actual_method)
                    candidates.append(candidate)
                    if best is None or key > best[0]:
                        best = (key, env.classifier, env.mask.copy(), env.n_synth,
                                dict(metrics), dict(candidate, actions=list(history)))
                print(f"{mode}: episode {episode+1}/{args.episodes+1}; "
                      f"best validation F1={best[0][0]:.4f}", flush=True)
        selected[mode] = best
    for mode, (_, clf, mask, n_synth, val, record) in selected.items():
        p = clf.predict_proba(Xt[:, mask])[:, 1]
        m = compute_metrics(yt, (p >= .5).astype(int), p)
        rows.append(dict(dataset=dataset, model=model, seed=seed, target_label=target,
                         mode=mode, **m, feature_reduction=1-float(mask.mean()),
                         n_features=int(mask.sum()), n_synth=n_synth,
                         val_macro_f1=val["macro_f1"]))
        selections[mode] = dict(record, selected_features=np.flatnonzero(mask).tolist())
        print(rows[-1], flush=True)
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "validation_candidates.csv", candidates)
    (out / "selected_actions.json").write_text(json.dumps(selections, indent=2))
    (out / "evaluation_config.json").write_text(json.dumps(
        dict(training=config, stochastic_episodes=args.episodes, deterministic_episodes=1,
             selection="validation Macro-F1, then G-Mean, then fewer features; reset excluded for trained modes",
             prior_test_seen=True), indent=2))
    plot(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=8, help="Stochastic episodes per mode, plus one deterministic episode")
    run(parser.parse_args())
