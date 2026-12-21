"""Adapters for the existing team modules; integrates Baselines, Env, XAI, Agent 1 & Agent 2."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (
    ROOT / "src",
    ROOT / "feature/agent1-fs/src",
    ROOT / "feature/agent2-da/src",
    ROOT / "feature/xai-shap/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agent2_da import Agent2Config, DAActionSpace, DAPolicyNetwork, DataAugmentationExecutor
from xai_shap.online import TreeSHAPImportanceProvider, LocalMisclassifiedSHAPExtractor
from agent1_fs.policy import FeatureSelectionActor
from joint_fsda_env.env import JointFSDAEnv, compute_metrics, FS, DA
from joint_fsda_env.augment import METHODS


class TeamAugmenter:
    def __init__(self, seed, max_synth_rows=None):
        self.executor = DataAugmentationExecutor(Agent2Config(random_state=seed))
        self.actual_method = 'none'
        self.fallback_reason = None
        self.max_synth_rows = max_synth_rows

    def __call__(self, method, X_cluster, X_all, y_all, n_new, rng):
        self.actual_method = 'none'
        self.fallback_reason = None
        if method == 'none' or n_new <= 0 or not len(X_cluster):
            return np.empty((0, X_all.shape[1]))
        if self.max_synth_rows is not None:
            n_new = min(int(n_new), int(self.max_synth_rows))
        self.executor.config.random_state = int(rng.integers(0, 2**31 - 1))
        if method in ('smote', 'adasyn') and len(X_cluster) >= 2:
            try:
                out = self.executor._oversample(X_all, y_all, X_cluster, 1, n_new, method)
                self.actual_method = method
                return out
            except (ValueError, RuntimeError) as exc:
                self.actual_method = 'noise_fallback'
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
        else:
            self.actual_method = 'noise' if method == 'noise' else 'noise_fallback'
            if method != 'noise':
                self.fallback_reason = f"cluster_size={len(X_cluster)} < 2"
        return self.executor._noise(X_cluster, n_new, rng)


class IntegratedEnv(JointFSDAEnv):
    """Keep frozen observation widths; add local SHAP severity to DA uncertainty.

    Cluster IDs remain those of the environment (not independently re-clustered).
    DA observes the previous step's projected-space diagnostics.
    """
    def __init__(self, *args, model='lightgbm', seed=42, max_synth_rows=None, n_jobs=1, **kwargs):
        self.global_shap = TreeSHAPImportanceProvider(max_samples=128, seed=seed)
        self.local_shap = LocalMisclassifiedSHAPExtractor(max_misclassified=128, seed=seed)
        self.team_augmenter = TeamAugmenter(seed, max_synth_rows=max_synth_rows)
        def factory():
            if model == 'xgboost':
                from xgboost import XGBClassifier
                clf = XGBClassifier(n_estimators=60, max_depth=4, n_jobs=n_jobs, random_state=seed)
            else:
                from lightgbm import LGBMClassifier
                clf = LGBMClassifier(n_estimators=60, num_leaves=15, n_jobs=n_jobs, verbose=-1, random_state=seed)
            self.classifier = clf
            return clf
        super().__init__(*args, seed=seed, classifier_factory=factory,
                         augmenter=self.team_augmenter, importance_provider=self.global_shap, **kwargs)

    def _fit_eval(self, mask, synth, X_sub=None):
        result = super()._fit_eval(mask, synth, X_sub)
        local = self.local_shap.extract(self.classifier, self.X_val[:, mask], self.y_val, mask)
        severity = np.abs(local.local_shap_subspace).mean(axis=1) if len(local.sample_positions) else np.empty(0)
        severity = severity / max(float(severity.max()), 1e-12) if len(severity) else severity
        for k in range(self.n_eff):
            rows = self.val_cluster[local.sample_positions] == k
            if rows.any():
                result['cluster_stats'][k, 2] = .5 * result['cluster_stats'][k, 2] + .5 * severity[rows].mean()
        return result


def decode_da(space, action, env):
    spec = space.decode(int(action))
    if spec['method'] == 'none':
        return dict(method=0, ratio=np.array([0.], np.float32), cluster=0)
    # Joseph's ratio = desired minority/majority; Ahmed's = fraction of gap.
    n_min = int(env.y_train.sum()); n_maj = len(env.y_train) - n_min
    ratio = np.clip((np.ceil(spec['ratio'] * n_maj) - n_min) / (n_maj - n_min), 0, 1)
    return dict(method=METHODS.index(spec['method']), ratio=np.array([ratio], np.float32), cluster=spec['cluster_id'])
