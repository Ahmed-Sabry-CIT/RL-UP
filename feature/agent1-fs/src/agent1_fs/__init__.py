"""``agent1_fs`` — Agent 1 (``pi_FS``) feature-selection component.

Owner: Shehab Hossam El-Din Helmy Mohamed (ID: 931230153)
Branch: ``feature/agent1-fs``
"""

from .actions import FeatureMaskActionSpace, MaskDelta
from .agent import (
    FS_AGENT,
    FeatureSelectionAgent,
    StepRecord,
    default_da_action,
    run_episode,
)
from .policy import (
    TORCH_AVAILABLE,
    FeatureSelectionActor,
    HeuristicFeaturePolicy,
    PolicyStep,
    build_policy,
)
from .redundancy import (
    REDUNDANCY_METRIC,
    RedundancyAnalyzer,
    redundancy_groups,
    redundancy_scores,
    safe_correlation_matrix,
)
from .state import (
    FS_OBS_SCALARS,
    FeatureObservation,
    FeatureObservationBuilder,
    ImportanceWiring,
    fs_observation_dim,
    n_features_from_observation,
    resolve_importance_provider,
)
from .subspace import SubspaceProjection

__all__ = [
    "FS_AGENT",
    "FS_OBS_SCALARS",
    "FeatureMaskActionSpace",
    "FeatureObservation",
    "FeatureObservationBuilder",
    "FeatureSelectionActor",
    "FeatureSelectionAgent",
    "HeuristicFeaturePolicy",
    "ImportanceWiring",
    "MaskDelta",
    "PolicyStep",
    "REDUNDANCY_METRIC",
    "RedundancyAnalyzer",
    "StepRecord",
    "SubspaceProjection",
    "TORCH_AVAILABLE",
    "build_policy",
    "default_da_action",
    "fs_observation_dim",
    "n_features_from_observation",
    "redundancy_groups",
    "redundancy_scores",
    "resolve_importance_provider",
    "run_episode",
    "safe_correlation_matrix",
    "train_reinforce",
]


def train_reinforce(*args, **kwargs):
    """Lazy re-export so importing the package does not require PyTorch."""
    from .training import train_reinforce as _train

    return _train(*args, **kwargs)
