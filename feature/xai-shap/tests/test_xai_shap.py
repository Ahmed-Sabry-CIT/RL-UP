"""Unit and integration tests for ``xai_shap`` (component: feature/xai-shap)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from xai_shap import (
    DualRoleXAIExtractor,
    LocalMisclassifiedSHAPExtractor,
    TreeSHAPImportanceProvider,
    active_feature_indices,
    align_sample_indices,
    expand_subspace_matrix,
    expand_subspace_vector,
    load_baselines_bundle,
    prepare_binary_env_data,
    sanity_check_against_baseline_top_features,
    select_feature_names,
    validate_alignment,
    validate_mask,
)
from xai_shap.offline import (
    compute_audit_snapshot,
    export_audit_json,
    plot_decision_boundary_audit,
    plot_shap_dependence,
    plot_shap_summary_beeswarm,
)


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def binary_split():
    X, y = make_classification(
        n_samples=800,
        n_features=14,
        n_informative=5,
        n_redundant=3,
        weights=[0.90, 0.10],
        flip_y=0.03,
        random_state=42,
    )
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    return X_tr, y_tr, X_va, y_va, [f"f{i}" for i in range(X.shape[1])]


@pytest.fixture(scope="module")
def multiclass_split():
    X, y = make_classification(
        n_samples=900,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        n_classes=3,
        weights=[0.60, 0.28, 0.12],
        random_state=7,
    )
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, stratify=y, random_state=7)
    return X_tr, y_tr, X_va, y_va, [f"mc_{i}" for i in range(X.shape[1])]


def _fit_tree(X, y, backend="rf"):
    if backend == "lightgbm":
        lgb = pytest.importorskip("lightgbm")
        clf = lgb.LGBMClassifier(n_estimators=30, num_leaves=15, random_state=0, verbose=-1, n_jobs=1)
    elif backend == "xgboost":
        xgb = pytest.importorskip("xgboost")
        clf = xgb.XGBClassifier(n_estimators=30, max_depth=4, random_state=0, verbosity=0, n_jobs=1)
    else:
        clf = RandomForestClassifier(n_estimators=25, max_depth=6, random_state=0, n_jobs=1)
    clf.fit(X, y)
    return clf


def _load_ahmed_env_module():
    candidates = [
        Path(__file__).resolve().parents[2] / "Env-mdp" / "joint_fsda_env",
        Path(
            r"C:\Users\Dr.whatsit\.gemini\antigravity\brain\8c9d3294-b12c-4be4-8f26-008f2e202a93"
            r"\scratch\extracted\env_mdp\Env-mdp\joint_fsda_env"
        ),
    ]
    pkg_dir = next((p for p in candidates if (p / "env.py").is_file()), None)
    if pkg_dir is None:
        return None
    pkg_name = "joint_fsda_env"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg
    spec = importlib.util.spec_from_file_location(f"{pkg_name}.env", pkg_dir / "env.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg_name}.env"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_saeed_baselines_modules():
    candidates = [
        Path(__file__).resolve().parents[2] / "baselines",
        Path(
            r"C:\Users\Dr.whatsit\.gemini\antigravity\brain\8c9d3294-b12c-4be4-8f26-008f2e202a93"
            r"\scratch\extracted\baselines"
        ),
    ]
    base_root = next((p for p in candidates if (p / "src" / "baselines" / "pipeline.py").is_file()), None)
    if base_root is None:
        return None
    pkg_dir = base_root / "src" / "baselines"
    pkg_name = "baselines"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg
    loaded = {}
    for sub in ("datasets", "splits", "preprocessing", "models"):
        fqn = f"{pkg_name}.{sub}"
        if fqn not in sys.modules:
            spec = importlib.util.spec_from_file_location(fqn, pkg_dir / f"{sub}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[fqn] = mod
            spec.loader.exec_module(mod)
        loaded[sub] = sys.modules[fqn]
    return loaded


# ---------------------------------------------------------- alignment tests
def test_mask_and_subspace_expansion_roundtrip():
    mask = np.array([1, 0, 1, 0, 0, 1], dtype=int)
    m = validate_mask(mask, n_features=6)
    assert np.array_equal(active_feature_indices(m), np.array([0, 2, 5]))
    assert select_feature_names(["a", "b", "c", "d", "e", "f"], m) == ["a", "c", "f"]

    full_vec = expand_subspace_vector([0.5, 0.2, 0.3], m)
    np.testing.assert_allclose(full_vec, [0.5, 0.0, 0.2, 0.0, 0.0, 0.3], atol=1e-6)

    sub_mat = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.25]])
    full_mat = expand_subspace_matrix(sub_mat, m)
    assert full_mat.shape == (2, 6)
    np.testing.assert_allclose(full_mat[:, [1, 3, 4]], 0.0)
    np.testing.assert_allclose(full_mat[:, [0, 2, 5]], sub_mat, atol=1e-6)


def test_alignment_rejects_mismatches():
    with pytest.raises(ValueError):
        validate_mask(np.zeros(5, dtype=bool))
    with pytest.raises(ValueError):
        expand_subspace_vector([1.0, 2.0], [1, 0, 1, 1])
    with pytest.raises(ValueError):
        validate_alignment(np.ones((4, 2)), [1, 1, 1], np.ones((4, 2)))
    with pytest.raises(ValueError):
        validate_alignment(np.ones((4, 2)), [1, 0, 1], np.array([[1.0, np.nan]] * 4))


def test_sample_row_id_alignment():
    row_ids = np.array([100, 205, 310, 415, 520])
    assert np.array_equal(align_sample_indices([1, 4], row_ids=row_ids, n_samples=5), np.array([205, 520]))
    with pytest.raises(IndexError):
        align_sample_indices([5], row_ids=row_ids, n_samples=5)


# --------------------------------------------------------- global SHAP tests
@pytest.mark.parametrize("backend", ["rf", "lightgbm", "xgboost"])
def test_global_treeshap_binary_masked(binary_split, backend):
    X_tr, y_tr, _, _, _ = binary_split
    F = X_tr.shape[1]
    mask = np.zeros(F, dtype=bool)
    mask[[0, 2, 3, 5, 7, 10, 12]] = True
    X_sub = X_tr[:, mask]

    clf = _fit_tree(X_sub, y_tr, backend=backend)
    provider = TreeSHAPImportanceProvider(max_samples=200, seed=42)

    vec = provider(clf, X_sub, y_tr, mask)
    assert vec.shape == (int(mask.sum()),)
    assert np.all(np.isfinite(vec)) and np.all(vec >= 0.0)
    np.testing.assert_allclose(vec, provider(clf, X_sub, y_tr, mask))

    res = provider.extract_global(clf, X_sub, y_tr, mask, normalize=True)
    assert res.full_importance.shape == (F,)
    assert np.all(res.full_importance[~mask] == 0.0)
    assert np.isclose(res.full_importance.sum(), 1.0, atol=1e-5)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_global_and_signed_local_shap_multiclass(multiclass_split, backend):
    X_tr, y_tr, X_va, y_va, _ = multiclass_split
    F = X_tr.shape[1]
    mask = np.arange(F) % 2 == 0

    clf = _fit_tree(X_tr[:, mask], y_tr, backend=backend)
    g_res = TreeSHAPImportanceProvider(max_samples=200, seed=42).extract_global(
        clf, X_tr[:, mask], y_tr, mask, normalize=True
    )
    assert g_res.full_importance.shape == (F,)
    assert np.all(g_res.full_importance[~mask] == 0.0)
    assert np.isclose(g_res.full_importance.sum(), 1.0, atol=1e-5)

    l_res = LocalMisclassifiedSHAPExtractor(max_misclassified=64).extract(
        clf, X_va[:, mask], y_va, mask
    )
    assert l_res.n_misclassified > 0
    assert l_res.local_shap_full.shape == (len(l_res.sample_positions), F)
    assert np.all(l_res.local_shap_full[:, ~mask] == 0.0)
    assert np.any(l_res.local_shap_subspace < 0.0) and np.any(l_res.local_shap_subspace > 0.0)


# ---------------------------------------------------------- local SHAP tests
def test_local_misclassified_shap_and_row_ids(binary_split):
    X_tr, y_tr, X_va, y_va, _ = binary_split
    F = X_tr.shape[1]
    mask = np.arange(F) < 9
    clf = _fit_tree(X_tr[:, mask], y_tr, backend="lightgbm")
    row_ids = np.arange(10_000, 10_000 + len(y_va))

    res = LocalMisclassifiedSHAPExtractor(max_misclassified=64, seed=42).extract(
        clf, X_va[:, mask], y_va, mask, row_ids=row_ids
    )
    assert res.n_total_val == len(y_va)
    assert res.local_shap_subspace.shape[1] == int(mask.sum())
    assert res.local_shap_full.shape == (len(res.sample_positions), F)
    assert np.all(res.local_shap_full[:, ~mask] == 0.0)
    assert np.array_equal(res.sample_row_ids, row_ids[res.sample_positions])


def test_local_misclassified_zero_errors_edge_case():
    X = np.vstack([np.full((40, 4), -3.0), np.full((20, 4), 3.0)])
    y = np.array([0] * 40 + [1] * 20)
    mask = np.array([True, True, False, True])
    clf = _fit_tree(X[:, mask], y, backend="rf")

    res = LocalMisclassifiedSHAPExtractor().extract(clf, X[:, mask], y, mask)
    assert res.n_misclassified == 0
    assert res.local_shap_full.shape == (0, 4)
    assert np.all(res.mean_abs_error_shap_full == 0.0)


# ------------------------------------ Upstream integration: Saeed baselines
@pytest.mark.parametrize("dataset_name", ["fraud", "healthcare", "network"])
def test_upstream_integration_with_saeed_baselines(dataset_name, tmp_path):
    mods = _load_saeed_baselines_modules()
    if mods is None:
        pytest.skip("Saeed's baselines package not found locally")

    raw = mods["datasets"].make_synthetic(dataset_name, seed=42)
    splits = mods["splits"].stratified_split(raw.X, raw.y, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=42)
    prep = mods["preprocessing"].TabularPreprocessor(mods["preprocessing"].PreprocessingConfig()).fit(splits["train"].X)

    X_tr = prep.transform(splits["train"].X)
    y_tr = splits["train"].y.to_numpy(dtype=int)
    X_va = prep.transform(splits["val"].X)
    y_va = splits["val"].y.to_numpy(dtype=int)
    val_row_ids = splits["val"].X.index.to_numpy(dtype=np.int64)
    feature_names = list(prep.feature_names_out_)

    ds_dir = tmp_path / dataset_name
    ds_dir.mkdir()
    np.savez_compressed(
        ds_dir / "arrays.npz",
        train_X=X_tr, train_y=y_tr, val_X=X_va, val_y=y_va, test_X=X_va, test_y=y_va,
    )
    (ds_dir / "schema.json").write_text(
        json.dumps({"dataset": dataset_name, "task": raw.task, "target_names": raw.target_names, "feature_names": feature_names}),
        encoding="utf-8",
    )
    val_df = splits["val"].X.copy()
    val_df.insert(0, "row_id", val_row_ids)
    val_df["__target__"] = y_va
    val_df.to_csv(ds_dir / "val.csv", index=False)

    model = mods["models"].build_model(
        "lightgbm", {"n_estimators": 40, "num_leaves": 15, "n_jobs": 1}, n_classes=len(raw.target_names), seed=42
    )
    mods["models"].fit_model(model, "lightgbm", X_tr, y_tr, X_va, y_va, imbalance="class_weight")
    base_top = mods["models"].feature_importances(model, feature_names, top_k=10)
    res_json = tmp_path / f"{dataset_name}__lightgbm.json"
    res_json.write_text(json.dumps({"threshold": 0.5, "top_features": base_top}), encoding="utf-8")

    bundle = load_baselines_bundle(ds_dir, result_json=res_json)
    assert np.array_equal(bundle.val_row_ids, val_row_ids)

    F = len(feature_names)
    mask = np.ones(F, dtype=bool)
    xai = DualRoleXAIExtractor(max_global_samples=256, max_misclassified=128, seed=42)
    g_res = xai.extract_global(model, X_tr, y_tr, mask, normalize=True)
    l_res = xai.extract_local_errors(model, X_va, y_va, mask, row_ids=bundle.val_row_ids)

    assert g_res.full_importance.shape == (F,)
    assert np.array_equal(l_res.sample_row_ids, val_row_ids[l_res.sample_positions])

    check = sanity_check_against_baseline_top_features(
        g_res.full_importance, feature_names, bundle.baseline_top_features, top_k=min(5, F)
    )
    assert check["overlap_count"] >= 1

    X_tr_b, y_tr_b, X_va_b, y_va_b = prepare_binary_env_data(X_tr, y_tr, X_va, y_va)
    assert set(np.unique(y_tr_b)) == {0, 1}
    assert (y_tr_b == 1).sum() < (y_tr_b == 0).sum()


# ------------------------------------ Downstream integration: JointFSDAEnv
def test_integration_with_joint_fsda_env(binary_split):
    env_mod = _load_ahmed_env_module()
    if env_mod is None:
        pytest.skip("Env-mdp/joint_fsda_env not found locally")

    X_tr, y_tr, X_va, y_va, _ = binary_split
    xai = DualRoleXAIExtractor(max_global_samples=128, max_misclassified=64, seed=42)
    env = env_mod.JointFSDAEnv(
        X_tr, y_tr, X_va, y_va,
        horizon=3,
        importance_provider=xai.importance_provider,
        seed=0,
    )
    obs, _ = env.reset(seed=0)
    assert env.observation_space(env_mod.FS).contains(obs[env_mod.FS])
    assert xai.importance_provider.last_result is not None
    assert xai.importance_provider.last_result.full_importance.shape == (env.F,)

    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, rewards, _, _, _ = env.step(actions)
        for a in obs:
            assert env.observation_space(a).contains(obs[a])
        assert np.isfinite(rewards[env_mod.FS])


# ------------------------------------------------------- offline plot tests
def test_offline_diagnostic_plots_and_audit_json(binary_split, tmp_path):
    X_tr, y_tr, X_va, y_va, names = binary_split
    F = X_tr.shape[1]
    full_mask = np.ones(F, dtype=bool)
    post_mask = np.arange(F) < 8

    clf_pre = _fit_tree(X_tr, y_tr, backend="lightgbm")
    clf_post = _fit_tree(X_tr[:, post_mask], y_tr, backend="lightgbm")

    pre_snap = compute_audit_snapshot(
        clf_pre, X_va, y_va, mask=full_mask, feature_names=names,
        label="Baseline", max_samples=120, metrics={"macro_f1": 0.61, "gmean": 0.72},
    )
    post_snap = compute_audit_snapshot(
        clf_post, X_va, y_va, mask=post_mask, feature_names=names,
        label="MARL", max_samples=120, metrics={"macro_f1": 0.68, "gmean": 0.79},
    )
    local_res = LocalMisclassifiedSHAPExtractor(max_misclassified=40).extract(
        clf_post, X_va[:, post_mask], y_va, post_mask
    )

    p_sum = plot_shap_summary_beeswarm(pre_snap, tmp_path / "summary.png")
    p_dep = plot_shap_dependence(post_snap, 0, tmp_path / "dep.png")
    p_aud = plot_decision_boundary_audit(pre_snap, post_snap, tmp_path / "audit.png")
    p_jsn = export_audit_json(pre_snap, post_snap, local_res, tmp_path / "report.json")

    for p in (p_sum, p_dep, p_aud, p_jsn):
        assert p.exists() and p.stat().st_size > 0

    report = json.loads(p_jsn.read_text(encoding="utf-8"))
    assert report["pre_optimization"]["n_features_active"] == F
    assert report["post_optimization"]["n_features_active"] == 8
    assert report["post_optimization"]["feature_reduction_pct"] > 0
