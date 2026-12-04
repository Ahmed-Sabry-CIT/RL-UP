"""Tests for Agent 1 (``pi_FS``): redundancy, state wiring, masks, projection, policy."""

from __future__ import annotations

import numpy as np
import pytest

from agent1_fs import (
    FS_AGENT,
    TORCH_AVAILABLE,
    build_policy,
    FeatureMaskActionSpace,
    FeatureObservationBuilder,
    FeatureSelectionAgent,
    HeuristicFeaturePolicy,
    ImportanceWiring,
    RedundancyAnalyzer,
    SubspaceProjection,
    fs_observation_dim,
    n_features_from_observation,
    redundancy_groups,
    redundancy_scores,
    resolve_importance_provider,
    run_episode,
    safe_correlation_matrix,
)
from agent1_fs.agent import default_da_action
from joint_fsda_env import DA, FS, JointFSDAEnv, make_demo_data


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def data():
    return make_demo_data(n=1200, seed=3)


@pytest.fixture(scope="module")
def env(data):
    X_tr, y_tr, X_va, y_va = data
    return JointFSDAEnv(X_tr, y_tr, X_va, y_va, horizon=4, seed=0)


@pytest.fixture(scope="module")
def importance(env):
    obs, _ = env.reset(seed=0)
    return obs[FS][env.F:2 * env.F]


# ---------------------------------------------------------------- redundancy
def test_redundancy_matches_environment(data, env):
    X_tr, *_ = data
    scores = redundancy_scores(safe_correlation_matrix(X_tr))
    assert scores.shape == (env.F,)
    np.testing.assert_allclose(scores, env.redundancy, atol=1e-5)


def test_redundancy_groups_recover_planted_copies(data):
    X_tr, *_ = data
    corr = safe_correlation_matrix(X_tr)
    groups = redundancy_groups(corr, 0.9)
    joined = {i for g in groups for i in g}
    assert len(groups) >= 3
    # make_demo_data plants features 8:12 as noisy copies of 0:4
    for i in range(8, 12):
        assert i in joined


def test_redundancy_analyzer_prunes_copies_not_originals(data):
    X_tr, *_ = data
    analyzer = RedundancyAnalyzer(threshold=0.9).fit(X_tr)
    imp = np.zeros(X_tr.shape[1])
    imp[:4] = 5.0                                   # originals carry the signal
    imp[8:12] = 1.0                                 # copies carry less
    prunable = analyzer.pruning_candidates(imp)
    assert set(range(8, 12)) <= set(prunable)
    assert not (set(range(4)) & set(prunable))
    assert analyzer.describe()["n_groups"] == len(analyzer.groups_)


def test_redundancy_rejects_bad_input():
    with pytest.raises(ValueError):
        safe_correlation_matrix(np.zeros((10, 3)) + np.nan)
    with pytest.raises(ValueError):
        safe_correlation_matrix(np.ones(10))
    with pytest.raises(ValueError):
        redundancy_groups(np.eye(3), threshold=0.0)


# ------------------------------------------------------------ state builder
def test_builder_reproduces_environment_observation(env):
    obs, _ = env.reset(seed=0)
    builder = FeatureObservationBuilder(env.redundancy)
    imp_sub = env.last["importance"][env.mask]
    built = builder.build(env.mask, imp_sub, t=0, horizon=env.T,
                          macro_f1=env.last["macro_f1"], gmean=env.last["gmean"])
    np.testing.assert_allclose(built, obs[FS], atol=1e-6)
    builder.validate(built)

    decoded = builder.decode(built)
    assert decoded.n_selected == env.F
    assert decoded.redundancy.shape == (env.F,)
    assert np.isclose(decoded.importance.sum(), 1.0, atol=1e-5)


def test_builder_layout_and_validation(env):
    assert fs_observation_dim(env.F) == 3 * env.F + 4
    builder = FeatureObservationBuilder(env.redundancy)
    assert builder.dim == env.F * 3 + 4
    mask = np.zeros(env.F, bool)
    mask[:5] = True
    obs = builder.build(mask, np.ones(5), t=2, horizon=4, macro_f1=0.7, gmean=0.8)
    assert obs.dtype == np.float32
    assert n_features_from_observation(obs) == env.F
    assert np.isclose(obs[3 * env.F], 0.5)          # t / horizon
    assert np.isclose(obs[3 * env.F + 3], 5 / env.F)

    with pytest.raises(ValueError):
        builder.build(mask, np.ones(3), t=0, horizon=4, macro_f1=0.5, gmean=0.5)
    with pytest.raises(ValueError):
        builder.build(np.zeros(env.F, bool), np.ones(env.F), t=0, horizon=4,
                      macro_f1=0.5, gmean=0.5)
    with pytest.raises(ValueError):
        n_features_from_observation(np.zeros(9))


def test_importance_wiring_validates_and_normalises():
    mask = np.zeros(6, bool)
    mask[[1, 4]] = True
    wiring = ImportanceWiring(lambda clf, X_sub, y, m: np.array([1.0, 3.0]))

    full = wiring(None, np.zeros((3, 2)), np.zeros(3), mask)
    assert full.shape == (6,)
    assert full[0] == 0.0 and full[3] == 0.0
    assert np.isclose(full.sum(), 1.0, atol=1e-6)
    assert np.isclose(full[1], 0.25) and np.isclose(full[4], 0.75)
    np.testing.assert_allclose(wiring.subvector(None, np.zeros((3, 2)), np.zeros(3), mask),
                               [0.25, 0.75], atol=1e-6)

    bad = ImportanceWiring(lambda *a: np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        bad(None, np.zeros((3, 2)), np.zeros(3), mask)
    with pytest.raises(ValueError):
        wiring(None, np.zeros((3, 2)), np.zeros(3), np.zeros(6, bool))


# -------------------------------------------------------------- action space
def test_mask_action_space_budgets_and_empty_repair():
    space = FeatureMaskActionSpace(10, min_features=3, max_features=6)
    scores = np.arange(10, dtype=float)

    repaired = space.repair(np.zeros(10, bool), scores=scores)
    assert repaired.sum() == 3
    assert set(np.flatnonzero(repaired)) == {9, 8, 7}     # highest scores kept
    assert space.contains(repaired.astype(np.int8))

    capped = space.from_probs(np.ones(10), scores=scores)
    assert capped.sum() == 6
    assert space.contains(capped)

    raised = space.repair(np.ones(10, bool), scores=scores)
    assert raised.sum() == 6


def test_mask_action_space_logits_deltas_and_errors():
    space = FeatureMaskActionSpace(8, min_features=2, core_features=[0])
    mask = space.from_logits(np.array([-5.0, 5.0, 5.0, -5.0, -5.0, -5.0, -5.0, -5.0]))
    assert mask[0] and mask[1] and mask[2]
    assert not mask[3]

    previous = np.ones(8, bool)
    current = mask
    delta = space.delta(previous, current)
    assert set(delta.pruned) >= {3, 4}
    assert delta.n_selected == int(mask.sum())
    assert 0.0 <= delta.feature_reduction < 1.0

    with pytest.raises(ValueError):
        space.from_logits(np.zeros(5))
    with pytest.raises(ValueError):
        space.repair(np.zeros(5, bool))
    with pytest.raises(ValueError):
        FeatureMaskActionSpace(4, min_features=5, max_features=2)

    sampled = space.sample(np.random.default_rng(0))
    assert space.contains(sampled)


# ------------------------------------------------------------------ subspace
def test_subspace_projection_roundtrip(data):
    X_tr, *_ = data
    mask = np.zeros(X_tr.shape[1], bool)
    mask[[0, 2, 5]] = True
    proj = SubspaceProjection(mask)

    X_sub = proj.project(X_tr)
    assert X_sub.shape == (len(X_tr), 3)
    np.testing.assert_allclose(proj.expand_matrix(X_sub)[:, mask], X_sub)
    np.testing.assert_allclose(proj.expand_matrix(X_sub)[:, ~mask], 0.0)

    vec = np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(proj.expand_vector(vec)[mask], vec)
    assert proj.expand_vector(vec)[~mask].sum() == 0.0

    report = proj.report(X_tr, importance=np.full(X_tr.shape[1], 1 / X_tr.shape[1]))
    assert report["n_selected"] == 3
    assert 0.0 < report["retained_variance"] <= 1.0
    assert np.isclose(report["retained_importance"], 3 / X_tr.shape[1])

    with pytest.raises(ValueError):
        proj.validate(X_tr, np.zeros(4))
    with pytest.raises(ValueError):
        SubspaceProjection(np.zeros(X_tr.shape[1], bool))
    with pytest.raises(ValueError):
        proj.project(X_tr[:, :5])


# ------------------------------------------------------------------- policies
def test_heuristic_policy_respects_budget_and_retains_importance(env, importance):
    policy = HeuristicFeaturePolicy(keep_fraction=0.5)
    agent = FeatureSelectionAgent(policy, env.F)
    obs, _ = env.reset(seed=0)
    mask = agent.act(obs[FS], explore=False)

    assert mask.shape == (env.F,)
    assert mask.sum() == 10
    assert env.action_space(FS).contains(mask.astype(np.int8))
    retained = importance[mask].sum() / importance.sum()
    assert retained > 0.7

    space = FeatureSelectionAgent(HeuristicFeaturePolicy(keep_fraction=1.0), env.F)
    assert space.act(obs[FS], explore=False).all()


def test_redundancy_penalty_changes_the_selected_subspace():
    # F=6, uniform importance, features 2 and 3 are duplicates of a kept feature
    F = 6
    obs = np.zeros(3 * F + 4, np.float32)
    obs[:F] = 1.0
    obs[F:2 * F] = 1.0 / F
    obs[2 * F:3 * F] = [0.0, 0.0, 0.9, 0.9, 0.0, 0.0]
    policy = HeuristicFeaturePolicy(keep_fraction=0.5, redundancy_weight=1.0)
    space = FeatureMaskActionSpace(F)
    mask = policy.act(obs, space, explore=False)

    assert mask.sum() == 3
    assert not mask[2] and not mask[3]          # redundant duplicates pruned
    assert mask[[0, 1, 4, 5]].sum() == 3        # zero-redundancy features kept


def test_agent_rejects_mismatched_observations(env):
    agent = FeatureSelectionAgent(HeuristicFeaturePolicy(), env.F)
    with pytest.raises(ValueError):
        agent.act(np.zeros(fs_observation_dim(env.F - 1), np.float32))
    with pytest.raises(ValueError):
        FeatureSelectionAgent(HeuristicFeaturePolicy(), 0)


def test_agent_action_dict_is_env_compatible(env):
    agent = FeatureSelectionAgent(HeuristicFeaturePolicy(), env.F)
    obs, _ = env.reset(seed=0)
    action = agent.env_action(obs[FS], explore=False, da_action=default_da_action())
    assert set(action) == {FS, DA}
    assert action[FS].shape == (env.F,)
    assert env.action_space(FS).contains(action[FS])

    _, rewards, terminated, truncated, info = env.step(action)
    assert np.isfinite(rewards[FS])
    assert 0 <= info[FS]["feature_reduction"] < 1
    assert info[FS]["n_features"] == int(action[FS].sum())


def test_rollout_completes_with_reported_reduction(env):
    agent = FeatureSelectionAgent(HeuristicFeaturePolicy(keep_fraction=0.6), env.F)
    result = run_episode(env, agent, seed=2, explore=False)
    assert 1 <= result["steps"] <= env.T
    assert result["done_reason"] in {"terminated", "truncated", "max_steps"}
    assert 0.0 < result["feature_reduction"] < 1.0
    assert 0.0 <= result["macro_f1"] <= 1.0
    for row in result["trace"]:
        assert 0 < row["n_selected"] <= env.F
        assert np.isfinite(row["reward"])


# --------------------------------------------------------------- torch actor
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_torch_actor_shapes_gradients_and_constraints(env, importance):
    import torch

    from agent1_fs import FeatureSelectionActor

    actor = FeatureSelectionActor(hidden=32, feature_dim=16)
    obs, _ = env.reset(seed=0)
    arr = obs[FS]

    logits = actor(arr)
    assert logits.shape == (env.F,)
    assert torch.isfinite(logits).all()

    batch = actor(torch.as_tensor(np.stack([arr, arr])))
    assert batch.shape == (2, env.F)

    batch.sum().backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    space = FeatureMaskActionSpace(env.F, min_features=3)
    step = actor.step(arr, space, explore=True, rng=np.random.default_rng(0))
    assert step.mask.shape == (env.F,)
    assert space.contains(step.mask)
    assert np.isfinite(step.log_prob) and step.entropy >= 0

    evaluate = actor.evaluate_actions(
        torch.as_tensor(arr).unsqueeze(0),
        torch.as_tensor(step.mask.astype(np.float32)).unsqueeze(0),
    )
    assert evaluate["log_prob"].shape == (1,)
    assert evaluate["entropy"].shape == (1,)

    loss, stats = actor.ppo_loss(
        torch.as_tensor(arr).unsqueeze(0),
        torch.as_tensor(step.mask.astype(np.float32)).unsqueeze(0),
        old_log_prob=np.array([step.log_prob], dtype=np.float32),
        advantages=np.array([0.5], dtype=np.float32),
    )
    assert torch.isfinite(loss)
    assert set(stats) >= {"policy_loss", "entropy", "approx_kl", "clip_fraction"}


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_reinforce_warm_start_is_reproducible(env):
    from agent1_fs import FeatureSelectionActor
    from agent1_fs.training import train_reinforce

    build = lambda: build_policy("torch", hidden=16, feature_dim=8, seed=0)
    assert isinstance(build(), FeatureSelectionActor)

    first = train_reinforce(env, build(), episodes=2, seed=0)
    second = train_reinforce(env, build(), episodes=2, seed=0)

    assert len(first["history"]) == 2
    assert first["mask"].shape == (env.F,)
    assert first["mask"].any()
    np.testing.assert_array_equal(first["mask"], second["mask"])
    assert np.isclose(first["best_return"], second["best_return"])


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_torch_actor_rollout_in_environment(env):
    from agent1_fs import FeatureSelectionActor

    actor = FeatureSelectionActor(hidden=32, feature_dim=16)
    agent = FeatureSelectionAgent(actor, env.F, seed=1)
    result = run_episode(env, agent, seed=4, explore=True)
    assert result["steps"] >= 1
    assert 0.0 <= result["feature_reduction"] < 1.0
    assert all(0 < row["n_selected"] <= env.F for row in result["trace"])


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_torch_actor_channel_layout_and_permutation_equivariance():
    import torch

    from agent1_fs import FeatureSelectionActor

    F = 6
    obs = np.zeros(3 * F + 4, dtype=np.float32)
    obs[:F] = 1.0
    obs[F:2 * F] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    obs[2 * F:3 * F] = 0.0
    obs[3 * F:] = [0.0, 0.5, 0.5, 1.0]

    torch.manual_seed(0)
    actor = FeatureSelectionActor(hidden=16, feature_dim=8, init_importance_gain=2.0)
    with torch.no_grad():
        logits = actor(obs).numpy()
    assert int(np.argmax(logits)) == F - 1

    perm = np.array([3, 5, 0, 4, 1, 2])
    obs_perm = obs.copy()
    obs_perm[:F] = obs[:F][perm]
    obs_perm[F:2 * F] = obs[F:2 * F][perm]
    obs_perm[2 * F:3 * F] = obs[2 * F:3 * F][perm]
    with torch.no_grad():
        logits_perm = actor(obs_perm).numpy()
    np.testing.assert_allclose(logits_perm, logits[perm], atol=1e-5)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_torch_actor_step_log_prob_matches_evaluate_actions_and_rng(env):
    from agent1_fs import FeatureSelectionActor

    actor = FeatureSelectionActor(hidden=16, feature_dim=8)
    obs, _ = env.reset(seed=0)
    arr = obs[FS]
    space = FeatureMaskActionSpace(env.F, min_features=5, max_features=5)

    st_a = actor.step(arr, space, explore=True, rng=np.random.default_rng(7))
    st_b = actor.step(arr, space, explore=True, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(st_a.mask, st_b.mask)
    ev_exp = actor.evaluate_actions(arr, st_a.mask.astype(np.float32))
    assert np.isclose(st_a.log_prob, float(ev_exp["log_prob"].item()), atol=1e-5)

    st_det = actor.step(arr, space, explore=False)
    np.testing.assert_array_equal(st_det.mask, actor.act(arr, space, explore=False))
    ev_det = actor.evaluate_actions(arr, st_det.mask.astype(np.float32))
    assert np.isclose(st_det.log_prob, float(ev_det["log_prob"].item()), atol=1e-5)


def test_mask_action_space_core_features_respect_max_features():
    space = FeatureMaskActionSpace(5, min_features=1, max_features=2, core_features=[4])
    scores = np.array([10.0, 9.0, 8.0, 1.0, 0.0])

    repaired = space.repair([1, 1, 1, 0, 0], scores=scores)
    assert int(repaired.sum()) == 2
    assert repaired[4]
    assert space.contains(repaired)

    topk = space.top_k(scores, k=2)
    assert int(topk.sum()) == 2
    assert topk[4]
    assert space.contains(topk)
    assert not space.contains([1, 1, 0, 0, 0])


def test_agent_reset_preserves_reproducibility(env):
    obs, _ = env.reset(seed=0)
    policy = HeuristicFeaturePolicy(keep_fraction=0.5)
    ag1 = FeatureSelectionAgent(policy, env.F, seed=42)
    ag2 = FeatureSelectionAgent(policy, env.F, seed=42)
    ag1.reset()
    ag2.reset()
    m1 = ag1.act(obs[FS], explore=True)
    m2 = ag2.act(obs[FS], explore=True)
    np.testing.assert_array_equal(m1, m2)


def test_importance_wiring_with_real_treeshap():
    pytest.importorskip("shap")
    pytest.importorskip("lightgbm")

    X_tr, y_tr, X_va, y_va = make_demo_data(n=300, seed=0)
    wiring = ImportanceWiring(resolve_importance_provider("shap"))
    env = JointFSDAEnv(X_tr, y_tr, X_va, y_va, horizon=2,
                       importance_provider=wiring.subvector, seed=0)
    env.reset(seed=0)
    mask = np.zeros(env.F, dtype=bool)
    mask[: env.F // 2] = True
    env.step({FS: mask.astype(np.int8), DA: default_da_action()})

    assert wiring.backend == "tree_shap"
    assert wiring.n_calls == 2
    assert wiring.last_full is not None
    assert np.isclose(wiring.last_full.sum(), 1.0, atol=1e-5)
    np.testing.assert_array_equal(wiring.last_full[~mask], 0.0)
