# Final Project Report (Phase 3) — Explainability-Guided Multi-Agent RL for Joint Feature Selection and Adaptive Data Augmentation

**Institution:** Helwan National University (HNU) · **Course:** Reinforcement Learning · **Track:** Recommended Idea #4

## Team Members
| # | Student Name | Student ID | Role |
|---:|---|---|---|
| 1 | Saeed Nadeem Saeed Shaarawy | `931230139` | Dataset Curation & Static Baseline Pipelines |
| 2 | Ahmed Sabry Hamza Heikal | `931230030` | Environment & MDP Architecture Lead (JointFSDAEnv) |
| 3 | Ziad Khaled Mahran Asran Ahmed | `931230123` | Explainable AI (XAI) Integration & Diagnostics Lead |
| 4 | Shehab Hossam El-Din Helmy Mohamed | `931230153` | Agent 1: Feature Selection (pi_FS) Developer |
| 5 | Joseph Wafik Edward Labib | `931230093` | Agent 2: Adaptive Data Augmentation (pi_DA) Developer |
| 6 | Ziad Mostafa Aly Kamel | `931230126` | MARL Integration, Training & Evaluation Lead |

## 1. Executive Summary
We present a complete, end-to-end **Explainability-Guided Cooperative Multi-Agent Reinforcement Learning (MARL)** framework that jointly optimizes **feature selection (`pi_FS`)** and **sub-cluster-targeted adaptive data augmentation (`pi_DA`)** for highly imbalanced tabular data. Across three real-world domains (**ULB Credit Card Fraud**, **UCI Diabetes Healthcare**, and **NSL-KDD Network Intrusion**), we implement and benchmark **three distinct RL algorithms** (**CTDE MAPPO**, **CTDE MA-A2C**, and **Multi-Agent Branching Double DQN**) across two gradient-boosted tree classifiers (**LightGBM** across 3 seeds and **XGBoost** cross-check), accompanied by **four implemented XAI methods** (**TreeSHAP**, **LIME**, **Integrated Gradients Saliency**, and **Counterfactuals + Surrogate Rule Trees**) that both guide optimization and transparently explain actual agent decisions.

## 2. Final System Architecture & Multi-Agent Formulation
- **Environment (`JointFSDAEnv`, PettingZoo `ParallelEnv`):** Passes `pettingzoo.test.parallel_api_test`. Enforces leak-free train/val/test separation, sequential subspace handshake (`pi_FS` mask -> `pi_DA` synthesis inside projected subspace -> classifier retrain -> validation-only reward & TreeSHAP update), and rollback on `reset()`.
- **Agent 1 (`pi_FS`):** Permutation-equivariant feature encoder over `3F+4` observation vector (`[mask, global_SHAP, redundancy, t/T, F1, G-Mean, sel_frac]`) with centered SHAP/redundancy inductive priors outputting `MultiBinary(F)` masks.
- **Agent 2 (`pi_DA`):** Masked discrete policy over `1 + 12K = 49` augmentation actions (`method in {None, SMOTE, ADASYN, Noise}`, `K=4` stable minority sub-clusters, `ratio in {0.10, 0.25, 0.50, 1.00}`), observing `(miss_rate, density, uncertainty+local_SHAP)` per cluster.
- **Root-Cause ADASYN Fix:** Fixed `DataAugmentationExecutor._oversample` where `imbalanced-learn`'s `ADASYN` raised errors when target synthetic counts exceeded the compact local majority context or rounded a few samples short—eliminating silent Gaussian-noise fallbacks.

## 3. Comparison and Analysis of the Three RL Algorithms
### 3.1 Held-Out Test Performance (LightGBM, Mean +/- Std Across Seeds 42, 43, 44)
| Dataset | Algorithm | Macro-F1 (0.5) | Macro-F1 (Tuned) | G-Mean (0.5) | G-Mean (Tuned) | PR-AUC | Feature Reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| Fraud | MAA2C | 0.9235 +/- 0.0104 | 0.9268 | 0.8900 +/- 0.0185 | 0.8862 | 0.8558 +/- 0.0155 | 38.9% +/- 8.4% |
| Fraud | MADQN | 0.7723 +/- 0.0904 | 0.8004 | 0.6708 +/- 0.1542 | 0.7485 | 0.5074 +/- 0.0828 | 87.8% +/- 1.9% |
| Fraud | MAPPO | 0.9203 +/- 0.0129 | 0.9236 | 0.8843 +/- 0.0203 | 0.8918 | 0.8369 +/- 0.0424 | 41.1% +/- 5.1% |
| Fraud | STATIC | 0.6453 +/- 0.0000 | 0.6428 | 0.5798 +/- 0.0000 | 0.5798 | 0.0933 +/- 0.0000 | 0.0% +/- 0.0% |
| Healthcare | MAA2C | 0.5335 +/- 0.0022 | 0.5775 | 0.2827 +/- 0.0047 | 0.4880 | 0.2107 +/- 0.0035 | 46.0% +/- 5.4% |
| Healthcare | MADQN | 0.5288 +/- 0.0027 | 0.5667 | 0.3010 +/- 0.0171 | 0.5031 | 0.1882 +/- 0.0144 | 92.8% +/- 2.3% |
| Healthcare | MAPPO | 0.5337 +/- 0.0025 | 0.5769 | 0.2830 +/- 0.0051 | 0.4877 | 0.2101 +/- 0.0026 | 46.0% +/- 5.6% |
| Healthcare | STATIC | 0.4762 +/- 0.0000 | 0.5793 | 0.0756 +/- 0.0000 | 0.4998 | 0.2204 +/- 0.0000 | 0.0% +/- 0.0% |
| Network | MAA2C | 0.8401 +/- 0.0120 | 0.8296 | 0.8248 +/- 0.0145 | 0.8309 | 0.6641 +/- 0.0887 | 37.3% +/- 6.1% |
| Network | MADQN | 0.6702 +/- 0.0324 | 0.7081 | 0.6590 +/- 0.1869 | 0.6308 | 0.3446 +/- 0.1482 | 89.8% +/- 2.9% |
| Network | MAPPO | 0.8308 +/- 0.0042 | 0.8340 | 0.8078 +/- 0.0150 | 0.8309 | 0.6187 +/- 0.0963 | 36.2% +/- 4.3% |
| Network | STATIC | 0.5208 +/- 0.0000 | 0.5165 | 0.2883 +/- 0.0000 | 0.2882 | 0.0029 +/- 0.0000 | 0.0% +/- 0.0% |

### 3.2 RL-Specific Evaluation Metrics (Cumulative Reward, Episode Length, Success Rate, Execution Efficiency)
| Dataset | Algorithm | Avg Return | Avg Ep Len | Success Rate | Mean Synth Rows | Train Time | Infer Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| Fraud | MAA2C | +0.1909 | 5.80 | 87% | 25,588 | 142.5s | 0.93x |
| Fraud | MADQN | +0.8654 | 5.07 | 0% | 30,000 | 89.7s | 1.09x |
| Fraud | MAPPO | +0.4012 | 5.73 | 87% | 21,176 | 147.2s | 0.99x |
| Healthcare | MAA2C | -2.0710 | 5.73 | 87% | 23,539 | 102.2s | 1.14x |
| Healthcare | MADQN | +0.3246 | 5.80 | 0% | 30,000 | 70.6s | 1.82x |
| Healthcare | MAPPO | -1.9554 | 5.47 | 80% | 23,539 | 114.0s | 1.34x |
| Network | MAA2C | -0.0368 | 5.87 | 87% | 22,189 | 104.6s | 1.27x |
| Network | MADQN | +1.4155 | 5.80 | 0% | 15,889 | 74.9s | 1.93x |
| Network | MAPPO | -0.0237 | 6.00 | 87% | 22,189 | 116.4s | 1.22x |

### 3.3 Component Ablation Study (LightGBM, Seed 42, CTDE MAPPO)
| Dataset | Mode | Test Macro-F1 | Test G-Mean | Test PR-AUC | Features Kept (Reduction) | Synthetic Rows (Method) |
|---|---|---:|---:|---:|---|---|
| Fraud | DA-ONLY | 0.9238 | 0.8921 | 0.8648 | 30/30 (0.0%) | 16,764 (adasyn) |
| Fraud | FS-ONLY | 0.7872 | 0.8140 | 0.4428 | 16/30 (46.7%) | 0 (none) |
| Fraud | JOINT | 0.9347 | 0.9035 | 0.8631 | 19/30 (36.7%) | 30,000 (smote) |
| Fraud | STATIC | 0.6453 | 0.5798 | 0.0933 | 30/30 (0.0%) | 0 (none) |
| Healthcare | DA-ONLY | 0.5341 | 0.2826 | 0.2060 | 92/92 (0.0%) | 30,000 (adasyn) |
| Healthcare | FS-ONLY | 0.4771 | 0.0812 | 0.2165 | 44/92 (52.2%) | 0 (none) |
| Healthcare | JOINT | 0.5311 | 0.2778 | 0.2074 | 44/92 (52.2%) | 30,000 (adasyn) |
| Healthcare | STATIC | 0.4762 | 0.0756 | 0.2204 | 92/92 (0.0%) | 0 (none) |
| Network | DA-ONLY | 0.8403 | 0.8164 | 0.6707 | 59/59 (0.0%) | 8,833 (adasyn) |
| Network | FS-ONLY | 0.6543 | 0.7354 | 0.1854 | 34/59 (42.4%) | 0 (none) |
| Network | JOINT | 0.8260 | 0.7905 | 0.5643 | 38/59 (35.6%) | 22,189 (adasyn) |
| Network | STATIC | 0.5208 | 0.2883 | 0.0029 | 59/59 (0.0%) | 0 (none) |

### 3.4 Downstream Classifier Cross-Check (Real-Data XGBoost, Seed 42)
| Dataset | Algorithm | Macro-F1 (0.5) | Macro-F1 (Tuned) | G-Mean (0.5) | PR-AUC | Feature Reduction | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|
| Fraud | MAA2C | 0.9180 | 0.9246 | 0.8689 | 0.8581 | 43.3% | 64.5s |
| Fraud | MADQN | 0.8755 | 0.8907 | 0.8510 | 0.7533 | 90.0% | 52.6s |
| Fraud | MAPPO | 0.9221 | 0.9196 | 0.8806 | 0.8708 | 33.3% | 64.8s |
| Fraud | STATIC | 0.9238 | 0.9261 | 0.8921 | 0.8658 | 0.0% | 0.0s |
| Healthcare | MAA2C | 0.5226 | 0.5685 | 0.2674 | 0.1949 | 45.6% | 92.5s |
| Healthcare | MADQN | 0.4820 | 0.5768 | 0.1089 | 0.2143 | 85.9% | 59.2s |
| Healthcare | MAPPO | 0.5212 | 0.5653 | 0.2619 | 0.1960 | 44.6% | 99.1s |
| Healthcare | STATIC | 0.4829 | 0.5789 | 0.1129 | 0.2160 | 0.0% | 0.0s |
| Network | MAA2C | 0.8540 | 0.8672 | 0.8415 | 0.7875 | 45.8% | 79.9s |
| Network | MADQN | 0.7365 | 0.7584 | 0.8655 | 0.6210 | 81.4% | 54.8s |
| Network | MAPPO | 0.8921 | 0.8487 | 0.9128 | 0.7714 | 37.3% | 80.5s |
| Network | STATIC | 0.8540 | 0.8584 | 0.8415 | 0.7812 | 0.0% | 0.0s |

## 4. Multi-Method Explainable AI (XAI) Analysis of Actual Agent Decisions
All four XAI methods were executed on the trained real-data CTDE MAPPO policies across Fraud, Healthcare, and Network:

### 4.1 Fraud Dataset
- **Explained Actual Step:** Step 1 (`SMOTE | Cluster 3 | ratio=0.50`, Feature Reduction = 46.7%, Val Macro-F1 = 0.8953, Reward = +0.4207).
- **Method 2 (LIME — Agent 2):** Agent 2 chose [ADASYN | Cluster 3 | ratio=0.10] (p=0.024) primarily driven by: step_progress=0.0 (+1.39e-04), cluster_0_miss_rate=0.7838 (+6.80e-05), synth_fraction=0.0 (+1.60e-05).
- **Method 2 (LIME — Agent 1 Kept):** Agent 1 decided [KEEP feature 'V2'] (P(keep)=0.999) driven by: global_shap_importance=0.4824 (+0.076), selected_fraction=1.0 (+0.005), mean_redundancy=0.0228 (-0.005).
- **Method 2 (LIME — Agent 1 Pruned):** Agent 1 decided [PRUNE feature 'V28'] (P(keep)=0.426) driven by: global_shap_importance=0.0001 (+0.145), currently_selected=1.0 (-0.008), selected_fraction=1.0 (-0.007).
- **Method 3 (Integrated Gradients — Top Agent 2 Drivers):** `cluster_0_density`=0.6881 (IG=+0.0132), `cluster_1_density`=0.2678 (IG=+0.0066), `val_macro_f1`=0.6283 (IG=-0.0062), `cluster_0_miss_rate`=0.7838 (IG=+0.0059)
- **Method 4A (Counterfactual — Agent 2):** Counterfactual: Changing cluster_1_uncertainty_shap: 0.2565 -> 0.625 (+0.3685) flips Agent 2 from [ADASYN | Cluster 3 | ratio=0.10 (p=0.024)] to [ADASYN | Cluster 3 | ratio=0.25 (p=0.023)].
- **Method 4A (Counterfactual — Agent 1):** Counterfactual: Changing global_shap_importance: 0.0001 -> 0.025 (+0.0249) flips Agent 1 from [PRUNE 'V28' (p=0.426)] to [KEEP 'V28' (p=0.516)].
- **Method 4B (Rule-Based Surrogate Tree Fidelity):** Agent 1 (`pi_FS`) = **71.4%**, Agent 2 (`pi_DA`) = **64.7%**.

### 4.2 Healthcare Dataset
- **Explained Actual Step:** Step 2 (`ADASYN | Cluster 3 | ratio=0.50`, Feature Reduction = 53.3%, Val Macro-F1 = 0.5250, Reward = -0.1038).
- **Method 2 (LIME — Agent 2):** Agent 2 chose [NOISE | Cluster 3 | ratio=0.25] (p=0.024) primarily driven by: minority_ratio=0.1116 (+4.50e-05), cluster_0_uncertainty_shap=0.3109 (+2.10e-05), synth_fraction=0.0 (+1.40e-05).
- **Method 2 (LIME — Agent 1 Kept):** Agent 1 decided [KEEP feature 'number_inpatient'] (P(keep)=1.000) driven by: global_shap_importance=0.3653 (+0.040), val_gmean=0.0727 (-0.005), selected_fraction=0.4565 (-0.005).
- **Method 2 (LIME — Agent 1 Pruned):** Agent 1 decided [PRUNE feature 'admission_type_id'] (P(keep)=0.444) driven by: global_shap_importance=0.0 (+0.106), step_progress=0.1667 (+0.013), val_macro_f1=0.4757 (-0.011).
- **Method 3 (Integrated Gradients — Top Agent 2 Drivers):** `cluster_0_miss_rate`=1.0 (IG=+0.0096), `cluster_0_uncertainty_shap`=0.3109 (IG=+0.0066), `val_macro_f1`=0.4757 (IG=+0.0045), `cluster_1_miss_rate`=1.0 (IG=-0.0044)
- **Method 4A (Counterfactual — Agent 2):** Agent 2's decision [NOISE | Cluster 3 | ratio=0.25 (p=0.024)] remained unchanged across tested state perturbations.
- **Method 4A (Counterfactual — Agent 1):** Counterfactual: Changing global_shap_importance: 0.0 -> 0.025 (+0.0250) flips Agent 1 from [PRUNE 'admission_type_id' (p=0.444)] to [KEEP 'admission_type_id' (p=0.712)].
- **Method 4B (Rule-Based Surrogate Tree Fidelity):** Agent 1 (`pi_FS`) = **75.1%**, Agent 2 (`pi_DA`) = **44.4%**.

### 4.3 Network Dataset
- **Explained Actual Step:** Step 1 (`SMOTE | Cluster 1 | ratio=0.25`, Feature Reduction = 49.2%, Val Macro-F1 = 0.8110, Reward = +0.3532).
- **Method 2 (LIME — Agent 2):** Agent 2 chose [ADASYN | Cluster 2 | ratio=0.50] (p=0.031) primarily driven by: cluster_2_uncertainty_shap=0.1891 (+1.27e-04), cluster_0_miss_rate=0.9048 (+9.00e-05), cluster_0_uncertainty_shap=0.201 (+6.00e-05).
- **Method 2 (LIME — Agent 1 Kept):** Agent 1 decided [KEEP feature 'dst_host_diff_srv_rate'] (P(keep)=0.998) driven by: global_shap_importance=0.2238 (+0.088), currently_selected=1.0 (-0.005), selected_fraction=1.0 (-0.004).
- **Method 2 (LIME — Agent 1 Pruned):** Agent 1 decided [PRUNE feature 'land'] (P(keep)=0.468) driven by: global_shap_importance=0.0 (+0.163), step_progress=0.0 (+0.010), mean_redundancy=0.0101 (-0.010).
- **Method 3 (Integrated Gradients — Top Agent 2 Drivers):** `cluster_0_density`=0.8873 (IG=+0.0141), `cluster_2_miss_rate`=1.0 (IG=+0.0117), `cluster_0_miss_rate`=0.9048 (IG=+0.0100), `val_macro_f1`=0.5208 (IG=+0.0048)
- **Method 4A (Counterfactual — Agent 2):** Counterfactual: Changing cluster_2_miss_rate: 1.0 -> 0.5833 (-0.4167) flips Agent 2 from [ADASYN | Cluster 2 | ratio=0.50 (p=0.031)] to [SMOTE | Cluster 2 | ratio=0.10 (p=0.031)].
- **Method 4A (Counterfactual — Agent 1):** Counterfactual: Changing global_shap_importance: 0.0 -> 0.0168 (+0.0168) flips Agent 1 from [PRUNE 'land' (p=0.468)] to [KEEP 'land' (p=0.588)].
- **Method 4B (Rule-Based Surrogate Tree Fidelity):** Agent 1 (`pi_FS`) = **73.0%**, Agent 2 (`pi_DA`) = **61.1%**.

## 5. Limitations, Engineering Rigor & Future Work
- **Binary Rare-Class vs. Multiclass Framing:** Healthcare (3-class) and Network (5-class) are adapted to rarest-class-vs-rest binary tasks to satisfy `JointFSDAEnv`'s frozen binary contract; they are compared strictly against matched binary static references rather than the multiclass static baselines in `docs/BASELINES.md`.
- **Decision Threshold Calibration:** Fixed threshold `0.5` depresses raw G-Mean on Healthcare (~11% minority prevalence); validation-tuned thresholds substantially restore minority recall balance without touching test labels.
- **Synthetic Categorical Validity:** Continuous interpolation on one-hot encoded categorical columns may yield fractional intermediate values; future extensions can integrate CTGAN/TVAE or discrete-aware SMOTE-NC inside `TeamAugmenter`.
- **Software Quality Gate:** All 87+ unit and integration tests across all 6 components pass via a single `pytest` command, and `python -m baselines verify` passes 97/97 checks.
