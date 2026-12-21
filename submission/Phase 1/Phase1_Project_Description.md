# Joint Feature Selection and Adaptive Data Augmentation
## An Explainability-Guided Multi-Agent Reinforcement Learning Framework for Imbalanced Tabular Learning

**Institution:** Helwan National University (HNU)  
**Course:** Reinforcement Learning (RL) Project — Phase 1 Submission  
**Selected Track:** Recommended Idea #4 — *Joint Feature Selection and Adaptive Data Augmentation*  

---

## Team Information

| # | Full Name | Student ID | Primary Engineering Role |
|---:|---|---|---|
| 1 | Saeed Nadeem Saeed Shaarawy | `931230139` | Dataset Curation & Static Baseline Pipelines |
| 2 | Ahmed Sabry Hamza Heikal | `931230030` | Environment & MDP Architecture Lead |
| 3 | Ziad Khaled Mahran Asran Ahmed | `931230123` | Explainable AI (XAI) Integration & Diagnostics Lead |
| 4 | Shehab Hossam El-Din Helmy Mohamed | `931230153` | Agent 1: Feature Selection ($\pi_{FS}$) Developer |
| 5 | Joseph Wafik Edward Labib | `931230093` | Agent 2: Adaptive Data Augmentation ($\pi_{DA}$) Developer |
| 6 | Ziad Mostafa Aly Kamel | `931230126` | MARL Integration, Training & Evaluation Lead |

---

## 1. Problem Statement and Identification of the Problem

Real-world tabular decision systems in high-stakes domains—including **financial fraud detection**, **network intrusion detection**, and **clinical hospital readmission prediction**—suffer simultaneously from two coupled challenges: **extreme class imbalance** and **high-dimensional feature redundancy**. In our three target real-world benchmarks, minority-to-majority imbalance reaches **577.9:1** on ULB Credit Card Fraud (492 frauds among 284,807 transactions), **647.5:1** on NSL-KDD Network Intrusion (119 U2R attacks among 148,517 records across 59 encoded features), and **4.8:1** on UCI Diabetes 130-US Hospitals Readmission (101,766 clinical encounters across 92 encoded features).

Conventional machine learning pipelines address feature selection and class-imbalance oversampling (such as SMOTE or ADASYN) as **static, uncoupled preprocessing steps**. This separation introduces three critical failure modes:
1. **Curse of Dimensionality in Synthetic Generation:** Applying k-nearest-neighbor interpolation (SMOTE/ADASYN) in unpruned, redundant feature spaces distorts Euclidean neighborhoods, generating out-of-manifold synthetic samples that inflate false positives and degrade precision.
2. **Signal Loss under Blind Pruning:** Static feature selection ignores minority-class decision boundaries, frequently discarding sparse or localized attributes that are essential for separating rare minority sub-clusters.
3. **Lack of Transparency and Trust:** Black-box automated preprocessing pipelines provide no auditable explanation of *why* specific features were removed or *why* synthetic samples were injected into a particular data region—blocking deployment in regulated clinical and financial environments.

## 2. Project Objectives and Expected Outcomes

### Core Objectives
1. **Coupled Optimization Framework:** Design and implement an end-to-end **Explainability-Guided Cooperative Multi-Agent Reinforcement Learning (MARL)** framework that jointly optimizes binary feature selection and sub-cluster-targeted data augmentation.
2. **Multi-Algorithm RL Comparison:** Implement, train, and systematically compare multiple distinct RL algorithms—**CTDE Multi-Agent PPO (MAPPO)**, **CTDE Multi-Agent Advantage Actor-Critic (MA-A2C)**, and **Multi-Agent Branching Double DQN (MA-BDQN)**—within a unified PettingZoo `ParallelEnv`.
3. **Rigorous Multi-Domain Evaluation:** Benchmark all algorithms against curated, leakage-free static baselines across three real-world domains (`Fraud`, `Healthcare`, `Network`) and two gradient-boosted tree classifiers (`LightGBM` and `XGBoost`), evaluated via Macro-F1, G-Mean, PR-AUC, feature reduction percentage, average cumulative reward, convergence stability, success rate, and execution efficiency.
4. **Actionable Multi-Method Explainability:** Integrate multiple XAI methods (**TreeSHAP**, **LIME**, **Integrated Gradients Saliency**, **Counterfactual Explanations**, and **Rule-Based Surrogate Trees**) to both guide optimization online and transparently explain *actual RL agent decisions* offline.

### Expected Outcomes
- **Predictive Performance Gain:** Consistent improvements in minority-sensitive metrics (**Macro-F1**, **G-Mean**, and **PR-AUC**) over matched unaugmented static baselines across domains.
- **Model Complexity Reduction:** Achieve **30%–60% feature reduction** while preserving >85% of predictive SHAP mass and accelerating downstream classifier inference.
- **Controlled Synthetic Quality:** Targeted sub-cluster augmentation with explicit distributional fidelity monitoring ($D_{\text{syn}}$ via Kolmogorov–Smirnov distance).
- **Auditable Decision Transparency:** Concrete per-decision explanations showing *why* Agent 1 retained/pruned individual features and *why* Agent 2 chose a specific augmentation method, cluster, and sampling ratio.

## 3. Role of Reinforcement Learning (RL)

Rather than relying on static heuristics or exhaustive combinatorial search over $2^F$ feature masks coupled with continuous/discrete augmentation choices, we formulate joint preprocessing as a **sequential finite-horizon Cooperative Markov Decision Process (MDP)** (`JointFSDAEnv`, horizon $T$, early stopping on validation stagnation):
- **Sequential Adaptation:** At each step $t$, agents observe how the previous feature mask and synthetic augmentation affected validation Macro-F1, G-Mean, feature-level SHAP attributions, and sub-cluster error profiles, then iteratively refine the preprocessing configuration.
- **Composite Multi-Objective Reward:** Both agents receive a shared, calibrated cooperative reward balancing predictive lift, minority recall balance, dimensionality reduction, and synthetic realism:
  $$R_t = \alpha \cdot \Delta \text{F1}_{\text{macro}} + \beta \cdot \text{G-Mean} - \gamma \cdot \frac{|F_{\text{selected}}|}{|F_{\text{total}}|} - \delta \cdot D_{\text{syn}}$$
  where $D_{\text{syn}}$ penalizes distributional drift between synthetic rows and real target-cluster samples.
- **Algorithmic Diversity & Comparison:** We implement and compare three complementary RL paradigms:
  1. **CTDE MAPPO** (on-policy clipped surrogate policy optimization with GAE and centralized value estimation for stable high-dimensional updates).
  2. **CTDE MA-A2C** (synchronous on-policy Advantage Actor-Critic without clipping, isolating the variance/stability impact of PPO's trust-region clipping).
  3. **MA-BDQN** (off-policy value-based Branching Dueling Double DQN with experience replay and soft target networks, solving the $2^F$ action space via per-feature Q-branches).

## 4. Role of Multi-Agent Systems (MAS) and Explainable AI (XAI)

### Multi-Agent System Architecture (CTDE Paradigm)
Decomposing the coupled problem into **two specialized, cooperating intelligent agents** under **Centralized Training with Decentralized Execution (CTDE)** avoids monolithic action-space explosion:
- **Agent 1 — Feature Selection ($\pi_{FS}$):** Observes $o^{FS}_t \in [0, 1]^{3F+4}$ containing the active binary mask, normalized global TreeSHAP importance vector, pairwise correlation redundancy vector, and episode/metric scalars. Outputs a binary mask $a^{FS}_t \in \{0, 1\}^F$ (`MultiBinary(F)`) that projects the dataset onto a compact subspace $X_{\text{sub}}$.
- **Agent 2 — Adaptive Data Augmentation ($\pi_{DA}$):** Observes $o^{DA}_t \in [0, 1]^{3K+4}$ capturing per-sub-cluster misclassification rate, local density, combined prediction uncertainty + local SHAP error severity across $K=4$ minority sub-clusters, plus class ratio and progress scalars. Outputs a discrete masked action selecting `(method ∈ {None, SMOTE, ADASYN, Noise}, target_cluster ∈ {0..K-1}, sampling_ratio ∈ {0.10, 0.25, 0.50, 1.00})`.
- **Agent Handshake & Coordination:** Within every environment transition, Agent 1 acts first to define the projected feature subspace, and Agent 2 immediately generates targeted minority synthetic samples *strictly inside that subspace*. During training, a centralized critic $V_\phi(s_t)$ conditioned on the concatenated global state $s_t = [o^{FS}_t, o^{DA}_t]$ assigns accurate credit across both agents; during deployment, each actor executes decentrally from its own local observation.

### Explainable AI (XAI) Integration — Dual Online & Decision-Audit Roles
1. **Online TreeSHAP Guidance (Method 1):** Inside every MDP step, **Global mean $|SHAP|$** informs $\pi_{FS}$ which features genuinely drive tree predictions (preventing blind pruning), while **Local TreeSHAP on misclassified validation samples** highlights high-error minority sub-clusters for $\pi_{DA}$. Offline, TreeSHAP produces pre- vs. post-MARL beeswarm summaries, dependence plots, and decision-boundary audits.
2. **LIME Explanations of Actual Agent Decisions (Method 2):** `LimeTabularExplainer` directly probes the trained $\pi_{FS}$ and $\pi_{DA}$ policy networks to quantify which observation variables pushed an agent to keep/prune a feature or trigger a specific augmentation strategy.
3. **Integrated Gradients Saliency Maps (Method 3):** Exact PyTorch path-integrated gradients attribute $\log \pi(a_t^* \mid o_t)$ back to every input observation channel across both actors.
4. **Counterfactual Explanations & Rule-Based Policy Surrogates (Method 4):** Identifies minimal state perturbations that flip an agent's chosen action and distills trained neural policies into human-readable `IF-THEN` decision trees with verified fidelity—delivering transparent, trustworthy RL preprocessing.
