"""Minority sub-cluster mapper for Agent 2 (pi_DA)."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder

from .utils import validate_validation_data, validate_xy


class MinoritySubClusterMapper:
    def __init__(self, config):
        self.config = config
        self.is_fitted = False

    def _density(self, X_min, labels, k_total):
        values = np.zeros(k_total, dtype=np.float32)
        for cid in range(k_total):
            cluster = X_min[labels == cid]
            if len(cluster) < 2:
                continue
            k = min(self.config.density_neighbors, len(cluster) - 1)
            nn = NearestNeighbors(n_neighbors=k + 1).fit(cluster)
            distances, _ = nn.kneighbors(cluster)
            mean_distance = distances[:, 1:].mean()
            values[cid] = 1.0 / (mean_distance + self.config.epsilon)
        max_value = values.max(initial=0.0)
        if max_value > 0:
            values /= max_value
        return values

    @staticmethod
    def _entropy(proba, eps=1e-8):
        p = np.clip(np.asarray(proba, dtype=float), eps, 1.0)
        ent = -(p * np.log(p)).sum(axis=1)
        denom = np.log(p.shape[1])
        return ent / denom if denom > 0 else np.zeros(len(p))

    def _shap_per_sample(self, shap_values, n_samples):
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values

        # SHAP may return a list: one (samples, features) array per class.
        if isinstance(shap_values, list):
            arrays = [np.asarray(v) for v in shap_values]
            if not arrays or any(a.shape[0] != n_samples for a in arrays):
                raise ValueError("SHAP list entries must start with the validation sample dimension.")
            arr = np.stack(arrays, axis=-1)
        else:
            arr = np.asarray(shap_values)

        if arr.shape[0] != n_samples:
            raise ValueError("SHAP first dimension must equal number of validation samples.")
        if arr.ndim == 1:
            scores = np.abs(arr)
        else:
            scores = np.abs(arr).mean(axis=tuple(range(1, arr.ndim)))
        return scores.astype(np.float32)

    def fit(self, X, y, val_X=None, val_y=None, val_proba=None,
            val_classes=None, local_shap_val=None):
        X, y = validate_xy(X, y, "Training dataset")
        validate_validation_data(X, val_X, val_y, val_proba)

        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        self.feature_dim = X.shape[1]
        self.label_encoder = LabelEncoder().fit(y)
        y_enc = self.label_encoder.transform(y)

        classes, counts = np.unique(y_enc, return_counts=True)
        self.minority_class = int(classes[np.argmin(counts)])
        minority_mask = y_enc == self.minority_class
        X_min = X[minority_mask]
        self.minority_indices_ = np.flatnonzero(minority_mask)
        self.n_minority = len(X_min)

        self.n_clusters_effective = min(self.config.n_clusters, len(X_min))
        if self.n_clusters_effective == 1:
            labels = np.zeros(len(X_min), dtype=int)
            centers = X_min.mean(axis=0, keepdims=True)
        else:
            km = KMeans(
                n_clusters=self.n_clusters_effective,
                random_state=self.config.random_state,
                n_init=self.config.kmeans_n_init
            )
            labels = km.fit_predict(X_min)
            centers = km.cluster_centers_

        self.cluster_labels = labels
        self.cluster_centers = centers
        self.cluster_sizes = np.bincount(labels, minlength=self.n_clusters_effective)
        self.cluster_density = self._density(X_min, labels, self.n_clusters_effective)
        self.cluster_uncertainty = np.zeros(self.n_clusters_effective, dtype=np.float32)
        self.cluster_error_rates = np.zeros(self.n_clusters_effective, dtype=np.float32)
        self.cluster_shap_importance = np.zeros(self.n_clusters_effective, dtype=np.float32)

        if val_X is not None:
            val_X = np.asarray(val_X, dtype=np.float32)
            val_y = np.asarray(val_y)
            val_y_enc = self.label_encoder.transform(val_y)
            nearest = pairwise_distances(val_X, centers).argmin(axis=1)

            aligned_proba = None
            if val_proba is not None:
                raw = np.asarray(val_proba, dtype=float)
                if val_classes is None:
                    # Only safe when probability columns already follow LabelEncoder order.
                    if raw.shape[1] != len(self.label_encoder.classes_):
                        raise ValueError("Pass val_classes to align probability columns to training labels.")
                    aligned_proba = raw
                else:
                    val_classes = np.asarray(val_classes)
                    if len(val_classes) != raw.shape[1] or set(val_classes.tolist()) != set(self.label_encoder.classes_.tolist()):
                        raise ValueError("val_classes must contain exactly the training classes.")
                    col_idx = [int(np.where(val_classes == cls)[0][0]) for cls in self.label_encoder.classes_]
                    aligned_proba = raw[:, col_idx]

                pred_enc = aligned_proba.argmax(axis=1)
                errors = (pred_enc != val_y_enc).astype(np.float32)
                entropy = self._entropy(aligned_proba, self.config.epsilon)

                for cid in range(self.n_clusters_effective):
                    m = nearest == cid
                    if m.any():
                        self.cluster_error_rates[cid] = errors[m].mean()
                        self.cluster_uncertainty[cid] = entropy[m].mean()

            if local_shap_val is not None:
                shap_scores = self._shap_per_sample(local_shap_val, len(val_X))
                for cid in range(self.n_clusters_effective):
                    m = nearest == cid
                    if val_proba is not None:
                        m = m & (pred_enc != val_y_enc)
                    if m.any():
                        self.cluster_shap_importance[cid] = shap_scores[m].mean()

        self.is_fitted = True
        return self

    def get_state_features(self):
        if not self.is_fitted:
            raise RuntimeError("Call mapper.fit() first.")

        # Fixed-size state: pad missing clusters to configured n_clusters.
        def pad(a):
            out = np.zeros(self.config.n_clusters, dtype=np.float32)
            out[:len(a)] = np.asarray(a, dtype=np.float32)
            return out

        return np.concatenate([
            np.array([self.n_minority, self.feature_dim], dtype=np.float32),
            pad(self.cluster_density),
            pad(self.cluster_uncertainty),
            pad(self.cluster_error_rates),
            pad(self.cluster_sizes),
            pad(self.cluster_shap_importance)
        ]).astype(np.float32)

    def get_cluster_summary(self):
        if not self.is_fitted:
            raise RuntimeError("Call mapper.fit() first.")
        return pd.DataFrame({
            "cluster_id": np.arange(self.n_clusters_effective),
            "size": self.cluster_sizes,
            "density": self.cluster_density,
            "uncertainty": self.cluster_uncertainty,
            "error_rate": self.cluster_error_rates,
            "shap_importance": self.cluster_shap_importance
        })
