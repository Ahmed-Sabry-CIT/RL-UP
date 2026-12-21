"""Data augmentation executor (SMOTE, ADASYN, Gaussian noise) for Agent 2 (pi_DA)."""

import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.neighbors import NearestNeighbors

from .utils import validate_xy


class DataAugmentationExecutor:
    def __init__(self, config):
        self.config = config

    def _new_sample_count(self, y_encoded, minority_class, ratio):
        _, counts = np.unique(y_encoded, return_counts=True)
        majority_count = int(counts.max())
        current_minority = int(np.sum(y_encoded == minority_class))
        desired_total = int(np.ceil(majority_count * ratio))
        return max(0, desired_total - current_minority)

    def _local_context(self, X, y_encoded, X_cluster, minority_class):
        maj = X[y_encoded != minority_class]
        if len(maj) == 0:
            raise ValueError("No non-minority samples available for SMOTE/ADASYN.")
        center = X_cluster.mean(axis=0)
        distances = np.linalg.norm(maj - center, axis=1)
        n_context = min(len(maj), max(10, 5 * len(X_cluster)))
        return maj[np.argsort(distances)[:n_context]]

    def _oversample(self, X, y_encoded, X_cluster, minority_class, n_new, method):
        if len(X_cluster) < 2:
            raise ValueError("At least two samples in the selected cluster are required.")

        X_context = self._local_context(X, y_encoded, X_cluster, minority_class)
        y_context = y_encoded[np.isin(X, X_context).all(axis=1)] if False else None
        # Keep context labels paired with the exact selected rows.
        maj_mask = y_encoded != minority_class
        X_maj = X[maj_mask]
        center = X_cluster.mean(axis=0)
        nearest_idx = np.argsort(np.linalg.norm(X_maj - center, axis=1))[:len(X_context)]
        X_context = X_maj[nearest_idx]
        y_context = y_encoded[maj_mask][nearest_idx]

        X_local = np.vstack([X_cluster, X_context])
        y_local = np.concatenate([
            np.full(len(X_cluster), minority_class, dtype=int),
            y_context.astype(int)
        ])

        if len(np.unique(y_local)) < 2:
            raise ValueError("Local training set must contain minority and non-minority classes.")

        target_count = len(X_cluster) + n_new
        k = min(self.config.smote_k_neighbors, len(X_cluster) - 1)
        n_majority_local = int(np.sum(y_local != minority_class))

        # imbalanced-learn requires sampling_strategy target_count <= local majority count
        # (especially for ADASYN where target_count > n_majority raises ValueError).
        # When requested n_new exceeds the compact local majority context, compute exact
        # SMOTE / ADASYN adaptive neighbor-weighted interpolation directly on X_cluster
        # using X_local for ADASYN's local difficulty density ratio.
        if target_count > n_majority_local:
            rng = np.random.default_rng(self.config.random_state)
            if method == "smote":
                weights = None
            elif method == "adasyn":
                k_ctx = min(self.config.adasyn_n_neighbors, len(X_local) - 1)
                nn_ctx = NearestNeighbors(n_neighbors=k_ctx + 1).fit(X_local)
                ctx_idx = nn_ctx.kneighbors(X_cluster, return_distance=False)[:, 1:]
                hardness = (y_local[ctx_idx] != minority_class).mean(axis=1)
                weights = hardness / hardness.sum() if hardness.sum() > 0 else None
            else:
                raise ValueError("method must be smote or adasyn")
            nn_min = NearestNeighbors(n_neighbors=k + 1).fit(X_cluster)
            neigh = nn_min.kneighbors(X_cluster, return_distance=False)[:, 1:]
            base = rng.choice(len(X_cluster), size=n_new, p=weights)
            pick = neigh[base, rng.integers(0, k, size=n_new)]
            lam = rng.random((n_new, 1))
            return (X_cluster[base] + lam * (X_cluster[pick] - X_cluster[base])).astype(np.float32)

        if method == "smote":
            sampler = SMOTE(
                sampling_strategy={minority_class: target_count},
                k_neighbors=k,
                random_state=self.config.random_state
            )
        elif method == "adasyn":
            k_a = min(self.config.adasyn_n_neighbors, len(X_cluster) - 1)
            sampler = ADASYN(
                sampling_strategy={minority_class: target_count},
                n_neighbors=k_a,
                random_state=self.config.random_state
            )
        else:
            raise ValueError("method must be smote or adasyn")

        X_res, y_res = sampler.fit_resample(X_local, y_local)
        # imbalanced-learn retains original rows first and appends generated rows.
        X_gen = np.asarray(X_res[len(X_local):], dtype=np.float32)
        y_gen = np.asarray(y_res[len(y_local):])
        X_gen = X_gen[y_gen == minority_class]
        if len(X_gen) == 0:
            raise RuntimeError(f"{method.upper()} generated no minority samples.")
        if len(X_gen) < n_new:
            # ADASYN's integer rounding of per-sample density quotas can legitimately
            # yield a few samples fewer than n_new; top up cleanly rather than failing.
            rng = np.random.default_rng(self.config.random_state)
            extra_idx = rng.integers(0, len(X_gen), size=n_new - len(X_gen))
            X_gen = np.vstack([X_gen, X_gen[extra_idx]]).astype(np.float32)
        return X_gen[:n_new]

    def _noise(self, X_cluster, n_new, rng, feature_types=None, feature_bounds=None):
        n_features = X_cluster.shape[1]
        if feature_types is None:
            feature_types = ["continuous"] * n_features
        if len(feature_types) != n_features:
            raise ValueError("feature_types length must equal number of features.")
        allowed = {"continuous", "binary", "categorical"}
        if any(t not in allowed for t in feature_types):
            raise ValueError(f"feature_types must be from {allowed}.")

        base = X_cluster[rng.integers(0, len(X_cluster), size=n_new)].copy()
        std = X_cluster.std(axis=0)
        noise = rng.normal(0, self.config.noise_scale * (std + self.config.epsilon), size=base.shape)
        synthetic = base + noise

        for j, kind in enumerate(feature_types):
            if kind in ("binary", "categorical"):
                # Noise is not meaningful for discrete features: copy a valid observed value.
                synthetic[:, j] = X_cluster[rng.integers(0, len(X_cluster), size=n_new), j]
            if feature_bounds is not None:
                if len(feature_bounds) != n_features:
                    raise ValueError("feature_bounds length must equal number of features.")
                lo, hi = feature_bounds[j]
                if lo > hi:
                    raise ValueError(f"Invalid bounds for feature {j}.")
                synthetic[:, j] = np.clip(synthetic[:, j], lo, hi)
        return synthetic.astype(np.float32)

    def apply(self, X, y, action, action_space, mapper,
              feature_types=None, feature_bounds=None, random_state=None):
        X, y = validate_xy(X, y, "Augmentation input")
        if not mapper.is_fitted:
            raise RuntimeError("Mapper must be fitted before augmentation.")
        if X.shape[1] != mapper.feature_dim:
            raise ValueError("Feature count differs from mapper training data.")
        if len(X) != len(mapper.X_train_) or not np.array_equal(y, mapper.y_train_) or not np.allclose(X, mapper.X_train_):
            raise ValueError("Augmentation must use the same X/y rows and order used in mapper.fit().")

        spec = action_space.decode(action)
        info = {
            "requested_method": spec["method"], "actual_method": "none",
            "cluster_id": spec["cluster_id"], "sampling_ratio": spec["ratio"],
            "n_synthetic": 0, "fallback_used": False,
            "fallback_reason": None, "noop": False
        }
        if spec["method"] == "none":
            info["noop"] = True
            return X.copy(), y.copy(), info

        cid = spec["cluster_id"]
        if cid >= mapper.n_clusters_effective:
            info["noop"] = True
            info["fallback_reason"] = "Selected cluster does not exist in this dataset."
            return X.copy(), y.copy(), info

        y_enc = mapper.label_encoder.transform(y)
        minority_class = mapper.minority_class
        X_min = X[y_enc == minority_class]
        X_cluster = X_min[mapper.cluster_labels == cid]
        n_new = self._new_sample_count(y_enc, minority_class, spec["ratio"])
        if n_new <= 0:
            info["noop"] = True
            return X.copy(), y.copy(), info
        if len(X_cluster) < self.config.min_samples_for_augmentation:
            info["noop"] = True
            info["fallback_reason"] = "Selected cluster has too few samples."
            return X.copy(), y.copy(), info

        rng = np.random.default_rng(self.config.random_state if random_state is None else random_state)
        method = spec["method"]
        try:
            if method in ("smote", "adasyn"):
                X_syn = self._oversample(X, y_enc, X_cluster, minority_class, n_new, method)
            elif method == "noise":
                X_syn = self._noise(X_cluster, n_new, rng, feature_types, feature_bounds)
            else:
                raise ValueError(f"Unsupported method: {method}")
            actual_method = method
        except Exception as exc:
            # Explicitly reported fallback; do not silently mislabel it as SMOTE/ADASYN.
            info["fallback_used"] = True
            info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            if len(X_cluster) < 2:
                info["noop"] = True
                return X.copy(), y.copy(), info
            nn = NearestNeighbors(n_neighbors=min(2, len(X_cluster))).fit(X_cluster)
            indices = nn.kneighbors(X_cluster, return_distance=False)
            generated = []
            for _ in range(n_new):
                i = int(rng.integers(len(X_cluster)))
                candidates = indices[i][1:]
                j = int(rng.choice(candidates)) if len(candidates) else i
                lam = rng.random()
                generated.append(X_cluster[i] + lam * (X_cluster[j] - X_cluster[i]))
            X_syn = np.asarray(generated, dtype=np.float32)
            actual_method = "interpolation_fallback"

        y_syn = np.repeat(mapper.label_encoder.inverse_transform([minority_class])[0], len(X_syn))
        X_out = np.vstack([X, X_syn]).astype(np.float32)
        y_out = np.concatenate([y, y_syn])
        info.update(actual_method=actual_method, n_synthetic=len(X_syn))
        return X_out, y_out, info
