"""Configuration dataclass for Agent 2 (pi_DA)."""

from dataclasses import dataclass
from typing import Tuple
import torch


@dataclass
class Agent2Config:
    n_clusters: int = 4
    kmeans_n_init: int = 10
    random_state: int = 42
    density_neighbors: int = 5

    # ratio = desired total minority count / majority count
    sampling_ratios: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
    augmentation_methods: Tuple[str, ...] = ("smote", "adasyn", "noise")

    smote_k_neighbors: int = 5
    adasyn_n_neighbors: int = 5
    noise_scale: float = 0.05

    hidden_dim: int = 128
    learning_rate: float = 3e-4
    use_local_critic: bool = True

    min_samples_for_augmentation: int = 2
    epsilon: float = 1e-8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
