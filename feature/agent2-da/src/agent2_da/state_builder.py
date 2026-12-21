"""Fixed-size state vector builder for Agent 2 (pi_DA)."""

import numpy as np
import torch


class DAStateBuilder:
    def __init__(self, config):
        self.config = config

    def build(self, mapper):
        state = mapper.get_state_features()
        if not np.isfinite(state).all():
            raise ValueError("State contains NaN or Inf.")
        expected = 2 + 5 * self.config.n_clusters
        if state.shape != (expected,):
            raise ValueError(f"Expected state shape {(expected,)}, got {state.shape}.")
        return state

    def batch(self, states):
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or not np.isfinite(states).all():
            raise ValueError("states must be a finite 2D array.")
        return torch.as_tensor(states, dtype=torch.float32, device=self.config.device)
