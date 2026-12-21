"""Seeding and input validation utilities for Agent 2 (pi_DA)."""

import random
import numpy as np
import pandas as pd
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed



def validate_xy(X, y, name="Dataset"):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError(f"{name}: X must be 2D and y must be 1D.")
    if len(X) != len(y) or len(X) == 0:
        raise ValueError(f"{name}: X/y lengths must match and be non-empty.")
    if X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError(f"{name}: X must have features and contain only finite values.")
    if pd.isna(y).any() or len(np.unique(y)) < 2:
        raise ValueError(f"{name}: y must contain at least two non-missing classes.")
    return X, y


def validate_validation_data(X_train, val_X=None, val_y=None, val_proba=None):
    if val_X is None and val_y is None and val_proba is None:
        return
    if val_X is None or val_y is None:
        raise ValueError("val_X and val_y must be supplied together.")

    val_X = np.asarray(val_X, dtype=np.float32)
    val_y = np.asarray(val_y)
    if val_X.ndim != 2 or val_X.shape[1] != X_train.shape[1]:
        raise ValueError("val_X must be 2D and have the same feature count as X_train.")
    if len(val_X) != len(val_y) or not np.isfinite(val_X).all():
        raise ValueError("Validation data has inconsistent lengths or non-finite features.")
    if val_proba is not None:
        p = np.asarray(val_proba, dtype=float)
        if p.ndim != 2 or len(p) != len(val_y):
            raise ValueError("val_proba must be 2D and match the validation sample count.")
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("val_proba must contain finite probabilities in [0, 1].")
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError("Each val_proba row must sum to 1.")
