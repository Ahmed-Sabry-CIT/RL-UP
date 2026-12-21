"""Diagnostics, unit checks, and edge-case tests from Agent 2 notebook."""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent2_da import Agent2Config, MinoritySubClusterMapper, PDAgent, set_seed


def test_agent2_pipeline_and_invariants():
    config = Agent2Config()
    set_seed(config.random_state)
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
        val_classes=baseline_model.classes_,
    )
    action, log_prob, value = agent.act(deterministic=False)
    X_augmented, y_augmented, _ = agent.execute(
        X_train, y_train, action, random_state=config.random_state
    )

    test_results = []

    def check(name, condition):
        ok = bool(condition)
        test_results.append((name, ok))
        print(("PASS" if ok else "FAIL") + ":", name)
        return ok

    check("Observation is finite", np.isfinite(observation).all())
    check("State dimension is fixed", observation.shape == (2 + 5 * config.n_clusters,))
    check("Action mask has at least one valid action", agent.get_action_mask().any())
    check("Selected action is in range", 0 <= action < agent.action_space.n_actions)
    check("Log probability is finite", torch.isfinite(log_prob).item())
    check("Critic returns one finite value", value is not None and value.numel() == 1 and torch.isfinite(value).all().item())
    check("Augmented X/y lengths match", len(X_augmented) == len(y_augmented))
    check("Feature count preserved", X_augmented.shape[1] == X_train.shape[1])
    check("Augmented features are finite", np.isfinite(X_augmented).all())
    check("Original labels are preserved", set(np.unique(y_augmented)) == set(np.unique(y_train)))

    noop_id = agent.action_space.encode()
    X_noop, y_noop, noop_info = agent.execute(X_train, y_train, noop_id)
    check("No-op preserves X exactly", np.array_equal(X_noop, X_train))
    check("No-op preserves y exactly", np.array_equal(y_noop, y_train))

    print(f"\nPassed {sum(v for _, v in test_results)}/{len(test_results)} tests.")
    assert all(ok for _, ok in test_results)


def test_edge_cases_labels_and_shap_shapes():
    config = Agent2Config()
    # Non-contiguous/string labels are handled by LabelEncoder.
    X_small, y_small_num = make_classification(
        n_samples=120, n_features=6, n_informative=4, n_redundant=0,
        weights=[0.9, 0.1], random_state=7
    )
    y_small = np.where(y_small_num == 1, "minority", "majority")
    small_config = Agent2Config(n_clusters=4, random_state=7)
    small_mapper = MinoritySubClusterMapper(small_config).fit(X_small, y_small)
    small_state = small_mapper.get_state_features()
    assert small_state.shape == (2 + 5 * small_config.n_clusters,)
    assert np.isfinite(small_state).all()

    # SHAP supported layouts: (samples, features), (samples, features, classes),
    # and list of per-class (samples, features) arrays.
    mapper_test = MinoritySubClusterMapper(config)
    s1 = mapper_test._shap_per_sample(np.ones((10, 6)), 10)
    s2 = mapper_test._shap_per_sample(np.ones((10, 6, 2)), 10)
    s3 = mapper_test._shap_per_sample([np.ones((10, 6)), np.ones((10, 6))], 10)
    assert s1.shape == s2.shape == s3.shape == (10,)

    print("Edge-case tests passed.")


if __name__ == "__main__":
    test_agent2_pipeline_and_invariants()
    test_edge_cases_labels_and_shap_shapes()
    print("All Agent 2 tests passed.")
