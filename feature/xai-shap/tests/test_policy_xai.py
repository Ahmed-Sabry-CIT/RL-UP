"""Tests for Multi-Method Agent-Decision XAI (LIME, Integrated Gradients, Counterfactuals, Rules)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (
    REPO_ROOT / "src",
    REPO_ROOT / "feature/xai-shap/src",
    REPO_ROOT / "feature/marl-ppo/src",
    REPO_ROOT / "feature/marl-ppo/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from algorithms import MARLConfig, train_algorithm
from integration import IntegratedEnv
from train_marl import data
from xai_shap.policy_xai import explain_trained_marl_decisions


@pytest.mark.parametrize("algorithm", ["mappo", "madqn"])
def test_multi_method_agent_decision_xai(algorithm, tmp_path):
    torch.set_num_threads(1)
    X, y, Xv, yv, *_ = data("demo", 42)
    env = IntegratedEnv(X, y, Xv, yv, horizon=3, seed=42)
    cfg = MARLConfig(algorithm=algorithm, updates=2, episodes_per_update=1, epochs=2, seed=42)
    trainer, *_ = train_algorithm(env, algorithm, cfg, mode="joint")

    feat_names = [f"feat_{i:02d}" for i in range(env.F)]
    report = explain_trained_marl_decisions(
        trainer,
        env,
        feat_names,
        tmp_path,
        dataset_label=f"demo_{algorithm}",
        n_rollout_episodes=2,
        seed=42,
    )

    assert (tmp_path / "agent_decisions_xai_panel.png").is_file()
    assert (tmp_path / "agent_decisions_xai_report.json").is_file()
    loaded = json.loads((tmp_path / "agent_decisions_xai_report.json").read_text(encoding="utf-8"))

    # Method 2: LIME
    assert len(loaded["method_2_lime"]["da_agent"]["top_contributions"]) >= 3
    assert len(loaded["method_2_lime"]["fs_agent_kept"]["top_contributions"]) >= 3
    # Method 3: Integrated Gradients Saliency
    assert len(loaded["method_3_integrated_gradients_saliency"]["da_agent"]["attributions"]) == env.da_obs_dim
    assert len(loaded["method_3_integrated_gradients_saliency"]["fs_agent"]["attributions"]) == 7
    # Method 4: Counterfactuals + Surrogate Rules
    assert "summary_text" in loaded["method_4_counterfactuals"]["da_agent"]
    assert 0.0 <= loaded["method_4_surrogate_rules"]["fs_agent"]["fidelity"] <= 1.0
    assert 0.0 <= loaded["method_4_surrogate_rules"]["da_agent"]["fidelity"] <= 1.0
    assert "Decision Rules" in loaded["method_4_surrogate_rules"]["da_agent"]["rules_text"]
