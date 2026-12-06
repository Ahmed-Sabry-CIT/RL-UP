"""Discrete action space for Agent 2 (pi_DA)."""

import numpy as np


class DAActionSpace:
    def __init__(self, config):
        self.n_clusters = int(config.n_clusters)
        self.actions = [{"cluster_id": None, "method": "none", "ratio": 0.0}]
        for cluster_id in range(self.n_clusters):
            for method in config.augmentation_methods:
                for ratio in config.sampling_ratios:
                    if ratio > 0:
                        self.actions.append({
                            "cluster_id": cluster_id,
                            "method": method,
                            "ratio": float(ratio)
                        })
        self.n_actions = len(self.actions)

    def encode(self, cluster_id=None, method="none", ratio=0.0):
        target = {"cluster_id": cluster_id, "method": method, "ratio": float(ratio)}
        if method == "none" or ratio == 0:
            target = {"cluster_id": None, "method": "none", "ratio": 0.0}
        for idx, item in enumerate(self.actions):
            if item == target:
                return idx
        raise ValueError(f"Unknown action: {target}")

    def decode(self, action_id):
        if not isinstance(action_id, (int, np.integer)) or not 0 <= int(action_id) < self.n_actions:
            raise ValueError(f"Action ID must be in [0, {self.n_actions - 1}].")
        return self.actions[int(action_id)].copy()

    def valid_action_mask(self, cluster_sizes, min_samples=2):
        cluster_sizes = np.asarray(cluster_sizes)
        if cluster_sizes.shape != (self.n_clusters,):
            raise ValueError(f"cluster_sizes must have shape ({self.n_clusters},).")
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True  # global no-op is always valid
        for i, action in enumerate(self.actions[1:], start=1):
            cid = action["cluster_id"]
            mask[i] = cluster_sizes[cid] >= min_samples
        return mask

    def __len__(self):
        return self.n_actions
