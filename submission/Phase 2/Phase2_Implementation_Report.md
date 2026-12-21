# Phase 2 Implementation Report — Explainability-Guided MARL for Joint Feature Selection & Adaptive Data Augmentation
**Institution:** Helwan National University (HNU) · **Track:** Idea #4 · **Status:** Full Integrated Prototype Complete (100% Core Components Implemented & Tested)
## 1. Project Overview and Objectives
This report documents the Phase 2 practical implementation of our cooperative Multi-Agent Reinforcement Learning (MARL) framework combining **Feature Selection (`pi_FS`)**, **Adaptive Data Augmentation (`pi_DA`)**, **three distinct RL algorithms** (`CTDE MAPPO`, `CTDE MA-A2C`, `MA-BDQN`), and **four integrated XAI methods** (`TreeSHAP`, `LIME`, `Integrated Gradients`, and `Counterfactuals + Surrogate Rules`) across three curated real-world imbalanced datasets (`Fraud`, `Healthcare`, `Network`).
## 2. System Architecture
The system is organized into six tightly integrated modules communicating over frozen, unit-tested interface contracts (`docs/INTERFACE_CONTRACT.md`):
- `src/baselines/`: Stratified 60/20/20 splits, leak-free `TabularPreprocessor`, static LightGBM & XGBoost baselines (`97/97` verify gate checks passing).
- `src/joint_fsda_env/`: PettingZoo `ParallelEnv` (`JointFSDAEnv`) passing `parallel_api_test`, enforcing the sequential `pi_FS -> pi_DA` subspace handshake and composite reward.
- `feature/xai-shap/src/xai_shap/`: Online Dual-Role `TreeSHAP` extractors (`online.py`), Offline audit plotting (`offline.py`), and Multi-Method Agent-Decision XAI (`policy_xai.py`: LIME, Integrated Gradients, Counterfactuals, Rule Trees).
- `feature/agent1-fs/src/agent1_fs/`: Permutation-equivariant `FeatureSelectionActor`, correlation redundancy analyzer, constrained mask action space, and subspace projection.
- `feature/agent2-da/src/agent2_da/`: `DAPolicyNetwork`, masked `DAActionSpace` (`49` discrete actions over `K=4` clusters x 3 methods x 4 ratios + No-op), `MinoritySubClusterMapper`, and `DataAugmentationExecutor` (SMOTE, ADASYN, Gaussian Noise).
- `feature/marl-ppo/src/`: `IntegratedEnv`, `TeamAugmenter`, and unified multi-algorithm trainers (`algorithms.py`: `MAPPOTrainer`, `MAA2CTrainer`, `MADQNTrainer`).
## 3. Description of Implemented Agents
| Agent | Role & Responsibility | Observation Space | Action Space | Coordination / Handshake |
|---|---|---|---|---|
| **Agent 1 (`fs_agent` / `pi_FS`)** | Prunes redundant/noisy features while preserving minority-predictive SHAP features | `Box[0,1]^(3F+4)`: `[mask(F), global_SHAP(F), redundancy(F), t/T, F1, G-Mean, sel_frac]` | `MultiBinary(F)` (1=keep, 0=prune; non-empty guard) | Acts first in every step; projects train/val matrices onto `X[:, mask]` |
| **Agent 2 (`da_agent` / `pi_DA`)** | Synthesizes targeted minority samples inside Agent 1's projected subspace | `Box[0,1]^(3K+4)`: `[(miss_rate, density, uncertainty+local_SHAP) x K, min_ratio, synth_frac, t/T, F1]` | Masked `Discrete(1+12K)` mapped to `Dict(method, ratio, cluster)` | Acts inside `X_sub` on stable environment cluster IDs; receives shared reward |

**Shared Cooperative Reward:** `R_t = 1.0 * dF1_macro + 0.5 * G-Mean - 0.5 * (F_sel / F_tot) - 1.0 * D_syn`.
## 4. Explanation of Implemented RL Techniques
1. **CTDE Multi-Agent PPO (`MAPPOTrainer`):** Decentralized actors (`FeatureSelectionActor`, `DAPolicyNetwork`) trained with a centralized state-value critic `V_phi(s_t)` over `s_t = [o_FS, o_DA]` (`3F+3K+8`), GAE (`gamma=0.99, lambda=0.95`), and clipped surrogate objective (`clip=0.2`, 4 epochs).
2. **CTDE Multi-Agent Advantage Actor-Critic (`MAA2CTrainer`):** Synchronous single-update on-policy Advantage Actor-Critic sharing the same centralized critic and GAE advantages without PPO ratio clipping or multi-epoch reuse.
3. **Multi-Agent Branching Double DQN (`MADQNTrainer` — Bonus 3rd RL Paradigm):** Off-policy value-based RL using a `BranchingDuelingFSQNet` (per-feature binary Q-branches + shared state value) for Agent 1 and a masked `DuelingDAQNet` for Agent 2, with experience replay (`capacity=4096`), Double DQN targets, and soft Polyak updates (`tau=0.05`).
## 5. Evaluation Methods & Experimental Results (LightGBM, 3 Seeds)
We implement **6 quantitative evaluation methods**: (1) Macro-F1 / G-Mean / PR-AUC, (2) Feature Reduction %, (3) Average Cumulative Reward, (4) Critic MSE / TD Loss Convergence, (5) Episode Success Rate & Length, and (6) Wall-clock Execution Time & Inference Speedup.

| Dataset | Algorithm | Macro-F1 (0.5) | G-Mean (0.5) | PR-AUC | Feature Reduction | Avg Return | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|
| Fraud | MAA2C | 0.9235 +/- 0.0104 | 0.8900 +/- 0.0185 | 0.8558 +/- 0.0155 | 38.9% +/- 8.4% | +0.191 | 142.5s |
| Fraud | MADQN | 0.7723 +/- 0.0904 | 0.6708 +/- 0.1542 | 0.5074 +/- 0.0828 | 87.8% +/- 1.9% | +0.865 | 89.7s |
| Fraud | MAPPO | 0.9203 +/- 0.0129 | 0.8843 +/- 0.0203 | 0.8369 +/- 0.0424 | 41.1% +/- 5.1% | +0.401 | 147.2s |
| Fraud | STATIC | 0.6453 +/- 0.0000 | 0.5798 +/- 0.0000 | 0.0933 +/- 0.0000 | 0.0% +/- 0.0% | +0.000 | 0.0s |
| Healthcare | MAA2C | 0.5335 +/- 0.0022 | 0.2827 +/- 0.0047 | 0.2107 +/- 0.0035 | 46.0% +/- 5.4% | -2.071 | 102.2s |
| Healthcare | MADQN | 0.5288 +/- 0.0027 | 0.3010 +/- 0.0171 | 0.1882 +/- 0.0144 | 92.8% +/- 2.3% | +0.325 | 70.6s |
| Healthcare | MAPPO | 0.5337 +/- 0.0025 | 0.2830 +/- 0.0051 | 0.2101 +/- 0.0026 | 46.0% +/- 5.6% | -1.955 | 114.0s |
| Healthcare | STATIC | 0.4762 +/- 0.0000 | 0.0756 +/- 0.0000 | 0.2204 +/- 0.0000 | 0.0% +/- 0.0% | +0.000 | 0.0s |
| Network | MAA2C | 0.8401 +/- 0.0120 | 0.8248 +/- 0.0145 | 0.6641 +/- 0.0887 | 37.3% +/- 6.1% | -0.037 | 104.6s |
| Network | MADQN | 0.6702 +/- 0.0324 | 0.6590 +/- 0.1869 | 0.3446 +/- 0.1482 | 89.8% +/- 2.9% | +1.416 | 74.9s |
| Network | MAPPO | 0.8308 +/- 0.0042 | 0.8078 +/- 0.0150 | 0.6187 +/- 0.0963 | 36.2% +/- 4.3% | -0.024 | 116.4s |
| Network | STATIC | 0.5208 +/- 0.0000 | 0.2883 +/- 0.0000 | 0.0029 +/- 0.0000 | 0.0% +/- 0.0% | +0.000 | 0.0s |

## 6. Implemented Explainable AI (XAI) Methods & Actual Decision Examples
Four XAI methods are implemented and integrated:
1. **TreeSHAP** (online active signals + offline pre/post beeswarm, dependence, decision-boundary audits on all 3 real datasets).
2. **LIME Tabular** directly explaining `pi_FS` and `pi_DA` decisions.
3. **Integrated Gradients Saliency** attributing `log pi(a*|o)` back to observation channels.
4. **Counterfactual Explanations & Surrogate Decision-Tree Rules** showing minimal flip conditions and IF-THEN policy fidelity.

- **Concrete Example (Fraud — LIME on Agent 2):** Agent 2 chose [ADASYN | Cluster 3 | ratio=0.10] (p=0.024) primarily driven by: step_progress=0.0 (+1.39e-04), cluster_0_miss_rate=0.7838 (+6.80e-05), synth_fraction=0.0 (+1.60e-05).
- **Concrete Example (Fraud — Counterfactual on Agent 2):** Counterfactual: Changing cluster_1_uncertainty_shap: 0.2565 -> 0.625 (+0.3685) flips Agent 2 from [ADASYN | Cluster 3 | ratio=0.10 (p=0.024)] to [ADASYN | Cluster 3 | ratio=0.25 (p=0.023)].
- **Concrete Example (Fraud — LIME on Agent 1):** Agent 1 decided [KEEP feature 'V2'] (P(keep)=0.999) driven by: global_shap_importance=0.4824 (+0.076), selected_fraction=1.0 (+0.005), mean_redundancy=0.0228 (-0.005).
- **Surrogate Policy Rule Fidelity (Fraud):** Agent 1 = `71.4%`, Agent 2 = `64.7%`.

## 7. Implementation Progress & Demonstration Instructions
- **Completed (>85% in Phase 2, finalized to 100% in Phase 3):** All 6 modules integrated on a unified branch, `87+` automated tests passing via `pytest`, `97/97` baseline verification checks passing, all 3 RL algorithms and 4 XAI methods verified on all 3 real datasets.
- **Run Working Demo:** `python scripts/run_demo.py` (fast live demo) or open `results/final_benchmark/interactive_demo.html` in any browser.
