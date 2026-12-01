"""xai_shap — TreeSHAP Online Signal Extraction & Offline Audit Diagnostics.

Component: ``feature/xai-shap``
Owner: Ziad Khaled Mahran Asran Ahmed (ID: 931230123)
"""

from .alignment import (
    active_feature_indices,
    align_sample_indices,
    expand_subspace_matrix,
    expand_subspace_vector,
    select_feature_names,
    validate_alignment,
    validate_mask,
)
from .bridges import (
    BaselinesBundle,
    load_baselines_bundle,
    prepare_binary_env_data,
    sanity_check_against_baseline_top_features,
)
from .online import (
    DualRoleXAIExtractor,
    GlobalSHAPResult,
    LocalMisclassifiedSHAPExtractor,
    LocalMisclassifiedSHAPResult,
    TreeSHAPImportanceProvider,
    compute_treeshap_matrix,
)

__all__ = [
    "BaselinesBundle",
    "DualRoleXAIExtractor",
    "GlobalSHAPResult",
    "LocalMisclassifiedSHAPExtractor",
    "LocalMisclassifiedSHAPResult",
    "TreeSHAPImportanceProvider",
    "active_feature_indices",
    "align_sample_indices",
    "compute_treeshap_matrix",
    "expand_subspace_matrix",
    "expand_subspace_vector",
    "load_baselines_bundle",
    "prepare_binary_env_data",
    "sanity_check_against_baseline_top_features",
    "select_feature_names",
    "validate_alignment",
    "validate_mask",
]
