"""Tests covering all three MARL algorithms (MAPPO, MA-A2C, MA-BDQN) and ADASYN fix."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

MARL_ROOT = Path(__file__).resolve().parents[1]
for p in (MARL_ROOT / "src", MARL_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from algorithms import ALGORITHMS, MARLConfig, build_trainer, train_algorithm
from integration import DA, FS, IntegratedEnv, TeamAugmenter
from train_marl import data


@pytest.mark.parametrize("algorithm", ["mappo", "maa2c", "madqn"])
def test_all_three_rl_algorithms_train_and_eval(algorithm):
    torch.set_num_threads(1)
    X, y, Xv, yv, Xt, yt, _ = data("demo", 42)
    env = IntegratedEnv(X, y, Xv, yv, horizon=3, seed=42)
    cfg = MARLConfig(
        algorithm=algorithm,
        updates=2,
        episodes_per_update=2,
        epochs=2,
        dqn_updates_per_collect=3,
        seed=42,
    )
    trainer, traces, updates, elapsed = train_algorithm(env, algorithm, cfg, mode="joint")

    assert len(updates) == 2
    assert len(traces) >= 2
    assert elapsed > 0.0
    for u in updates:
        assert np.isfinite(u["loss"])
        assert np.isfinite(u["mean_episode_return"])
        assert np.isfinite(u["mean_episode_length"])

    # Verify deterministic evaluation and XAI-compatible probability APIs
    trainer.eval_mode()
    obs, _ = env.reset(seed=99)
    act, mask, aid, _, _ = trainer.action(obs, deterministic=True)
    assert env.action_space(FS).contains(act[FS])
    assert env.action_space(DA).contains(act[DA])
    assert mask.sum() >= 1

    with torch.no_grad():
        fs_p = trainer.fs_keep_probs(torch.as_tensor(obs[FS], dtype=torch.float32))
        da_p = trainer.da_action_probs(torch.as_tensor(obs[DA], dtype=torch.float32))
    assert fs_p.shape == (env.F,)
    assert torch.all((fs_p >= 0.0) & (fs_p <= 1.0))
    assert da_p.shape == (trainer.space.n_actions,)
    assert np.isclose(float(da_p.sum().item()), 1.0, atol=1e-4)

    # Verify checkpoint round-trip
    ckpt = trainer.state_dict()
    reloaded = build_trainer(algorithm, env, cfg, mode="joint")
    reloaded.load_state_dict(ckpt)
    reloaded.eval_mode()
    act2, mask2, aid2, _, _ = reloaded.action(obs, deterministic=True)
    assert np.array_equal(mask, mask2)
    assert aid == aid2


def test_adasyn_large_imbalance_no_silent_fallback():
    """ADASYN must succeed cleanly even when n_new exceeds compact local majority context."""
    rng = np.random.default_rng(7)
    X_maj = rng.normal(0.0, 1.0, size=(2000, 6))
    X_min = rng.normal(2.0, 0.5, size=(20, 6))
    X_all = np.vstack([X_maj, X_min])
    y_all = np.array([0] * len(X_maj) + [1] * len(X_min))

    aug = TeamAugmenter(seed=42)
    synth = aug("adasyn", X_min, X_all, y_all, 1500, rng)
    assert synth.shape == (1500, 6)
    assert np.isfinite(synth).all()
    assert aug.actual_method == "adasyn"
    assert aug.fallback_reason is None
