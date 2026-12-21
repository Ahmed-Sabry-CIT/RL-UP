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
from .policy_xai import (
    CounterfactualExplanation,
    CounterfactualPolicyExplainer,
    LimeDecisionExplanation,
    LimePolicyExplainer,
    PolicySaliencyExplainer,
    SaliencyExplanation,
    SurrogateRuleExplainer,
    SurrogateRuleReport,
    da_observation_feature_names,
    explain_trained_marl_decisions,
    format_da_action_label,
    fs_feature_context_names,
    plot_agent_xai_panel,
)

__all__ = [
    "BaselinesBundle",
    "CounterfactualExplanation",
    "CounterfactualPolicyExplainer",
    "DualRoleXAIExtractor",
    "GlobalSHAPResult",
    "LimeDecisionExplanation",
    "LimePolicyExplainer",
    "LocalMisclassifiedSHAPExtractor",
    "LocalMisclassifiedSHAPResult",
    "PolicySaliencyExplainer",
    "SaliencyExplanation",
    "SurrogateRuleExplainer",
    "SurrogateRuleReport",
    "TreeSHAPImportanceProvider",
    "active_feature_indices",
    "align_sample_indices",
    "compute_treeshap_matrix",
    "da_observation_feature_names",
    "expand_subspace_matrix",
    "expand_subspace_vector",
    "explain_trained_marl_decisions",
    "format_da_action_label",
    "fs_feature_context_names",
    "load_baselines_bundle",
    "plot_agent_xai_panel",
    "prepare_binary_env_data",
    "sanity_check_against_baseline_top_features",
    "select_feature_names",
    "validate_alignment",
    "validate_mask",
]
