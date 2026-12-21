"""PyTorch policy network and PDAgent wrapper for Agent 2 (pi_DA)."""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .action_space import DAActionSpace
from .executor import DataAugmentationExecutor
from .mapper import MinoritySubClusterMapper
from .state_builder import DAStateBuilder


class DAPolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, use_local_critic=True):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.critic = (
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
            if use_local_critic else None
        )

    def forward(self, state):
        features = self.encoder(state)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1) if self.critic is not None else None
        return logits, value

    def get_distribution(self, state, action_mask=None):
        logits, value = self.forward(state)
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and logits.shape[0] > 1:
                mask = mask.expand(logits.shape[0], -1)
            if mask.shape != logits.shape:
                raise ValueError(f"Mask shape {tuple(mask.shape)} != logits shape {tuple(logits.shape)}.")
            if not mask.any(dim=-1).all():
                raise ValueError("Each state must have at least one valid action.")
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return Categorical(logits=logits), value

    def act(self, state, action_mask=None, deterministic=False):
        if state.ndim == 1:
            state = state.unsqueeze(0)
        distribution, value = self.get_distribution(state, action_mask)
        action = distribution.probs.argmax(dim=-1) if deterministic else distribution.sample()
        return action, distribution.log_prob(action), value


class PDAgent:
    def __init__(self, config):
        self.config = config
        self.action_space = DAActionSpace(config)
        self.mapper = MinoritySubClusterMapper(config)
        self.state_builder = DAStateBuilder(config)
        self.executor = DataAugmentationExecutor(config)
        self.policy = None
        self.last_state = None

    def observe(self, X, y, val_X=None, val_y=None, val_proba=None,
                val_classes=None, local_shap_val=None):
        self.mapper.fit(X, y, val_X, val_y, val_proba, val_classes, local_shap_val)
        state = self.state_builder.build(self.mapper)
        if self.policy is None:
            self.policy = DAPolicyNetwork(
                len(state), self.action_space.n_actions,
                self.config.hidden_dim, self.config.use_local_critic
            ).to(self.config.device)
        elif self.policy.encoder[0].in_features != len(state):
            raise RuntimeError("State dimension changed unexpectedly.")
        self.last_state = state
        return state

    def get_action_mask(self):
        if not self.mapper.is_fitted:
            raise RuntimeError("Call observe() first.")
        sizes = np.zeros(self.config.n_clusters, dtype=int)
        sizes[:self.mapper.n_clusters_effective] = self.mapper.cluster_sizes
        return self.action_space.valid_action_mask(sizes, self.config.min_samples_for_augmentation)

    def act(self, state=None, deterministic=False):
        if self.policy is None:
            raise RuntimeError("Call observe() before act().")
        state = self.last_state if state is None else np.asarray(state, dtype=np.float32)
        if state is None:
            raise ValueError("No state available.")
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.config.device)
        mask_t = torch.as_tensor(self.get_action_mask(), dtype=torch.bool, device=self.config.device)
        self.policy.eval()
        with torch.no_grad():
            action, log_prob, value = self.policy.act(state_t, mask_t, deterministic)
        return int(action.item()), log_prob.squeeze(), value

    def execute(self, X, y, action, feature_types=None, feature_bounds=None, random_state=None):
        return self.executor.apply(
            X, y, action, self.action_space, self.mapper,
            feature_types, feature_bounds, random_state
        )

    def get_cluster_summary(self):
        return self.mapper.get_cluster_summary()
