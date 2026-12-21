# Explainability-Guided Multi-Agent RL — Joint Feature Selection & Adaptive Data Augmentation

**Helwan National University (HNU) · Reinforcement Learning Project · Track: Recommended Idea #4**

An integrated **Cooperative Multi-Agent Reinforcement Learning (MARL)** and **Multi-Method Explainable AI (XAI)** framework that jointly optimizes **binary feature selection ($\pi_{FS}$)** and **sub-cluster-targeted adaptive data augmentation ($\pi_{DA}$)** for highly imbalanced tabular data across **Financial Fraud**, **Healthcare Readmission**, and **Network Intrusion**.

## Team Members & Integrated Components

| Component | Package / Path | Owner & Student ID |
|---|---|---|
| Dataset curation + static baselines | `src/baselines/` | Saeed Nadeem Saeed Shaarawy (`931230139`) |
| Environment & MDP (`JointFSDAEnv`) | `src/joint_fsda_env/` | Ahmed Sabry Hamza Heikal (`931230030`) |
| TreeSHAP + 4-Method Agent-Decision XAI | `feature/xai-shap/` | Ziad Khaled Mahran Asran Ahmed (`931230123`) |
| Agent 1: Feature Selection ($\pi_{FS}$) | `feature/agent1-fs/` | Shehab Hossam El-Din Helmy Mohamed (`931230153`) |
| Agent 2: Adaptive Data Augmentation ($\pi_{DA}$) | `feature/agent2-da/` | Joseph Wafik Edward Labib (`931230093`) |
| Multi-Algorithm MARL & Evaluation | `feature/marl-ppo/` + `scripts/` | Ziad Mostafa Aly Kamel (`931230126`) |

## Key Capabilities Delivered (10/10 Criteria + Bonus)

- **Multi-Agent System (CTDE PettingZoo `ParallelEnv`):** Two cooperating agents (`fs_agent` / $\pi_{FS}$ and `da_agent` / $\pi_{DA}$) executing a sequential subspace handshake ($X_{\text{sub}} = X[:, \text{mask}]$ → targeted minority sub-cluster synthesis inside $X_{\text{sub}}$ → classifier retraining → validation-only shared composite reward $R_t = \alpha \Delta\text{F1} + \beta\text{G-Mean} - \gamma(|F_{\text{sel}}|/|F_{\text{tot}}|) - \delta D_{\text{syn}}$).
- **Three Distinct RL Algorithms Compared Head-to-Head (`feature/marl-ppo/src/algorithms.py`):**
  1. **CTDE MAPPO** — On-policy Proximal Policy Optimization with centralized state-value critic, GAE, and clipped surrogate updates.
  2. **CTDE MA-A2C** — Synchronous on-policy Advantage Actor-Critic with centralized baseline (without PPO clipping or multi-epoch reuse).
  3. **MA-BDQN** — Off-policy value-based **Branching Dueling Double DQN** with per-feature binary Q-branches (`MultiBinary(F)`), masked Dueling Double DQN for $\pi_{DA}$, experience replay, and soft Polyak target networks.
- **Four Implemented XAI Methods (`feature/xai-shap/src/xai_shap/`):**
  1. **TreeSHAP** — Online global mean `|SHAP|` (for $\pi_{FS}$) & local misclassified SHAP (for $\pi_{DA}$), plus offline Pre-/Post-MARL Beeswarm, Dependence, and Decision Boundary Audits on all 3 real datasets.
  2. **LIME Tabular (`LimePolicyExplainer`)** — Local surrogate explanations directly explaining actual $\pi_{DA}$ and $\pi_{FS}$ agent decisions.
  3. **Integrated Gradients Saliency (`PolicySaliencyExplainer`)** — White-box PyTorch path-integrated gradients attributing $\log \pi(a_t^* \mid o_t)$ back to observation inputs.
  4. **Counterfactual Explanations & Surrogate Rule Trees (`CounterfactualPolicyExplainer`, `SurrogateRuleExplainer`)** — Minimal state perturbations flipping actual agent decisions + distilled `IF-THEN` policy rules with measured fidelity.
- **Six Quantitative Evaluation Methods:** Macro-F1 / G-Mean / PR-AUC (both fixed `0.5` contract threshold and validation-tuned threshold), Feature Reduction %, Average Cumulative Reward, Critic MSE / TD Loss Convergence, Multi-Objective Success Rate & Episode Length, and Wall-Clock Runtime & Inference Speedup across **LightGBM (3 seeds)** and **XGBoost**.

## Verified Real-Data Results (LightGBM, Mean ± Std Across Seeds 42, 43, 44)

| Dataset | Algorithm | Test Macro-F1 (0.5) | Macro-F1 (Tuned) | Test G-Mean (0.5) | Test PR-AUC | Feature Reduction | Success Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fraud** | Static Baseline | 0.6453 | 0.6428 | 0.5798 | 0.0933 | 0.0% | — |
| **Fraud** | **CTDE MAPPO** | **0.9203 ± 0.0129** | **0.9236** | **0.8843 ± 0.0203** | **0.8369 ± 0.0424** | **41.1% ± 5.1%** | **87%** |
| **Fraud** | **CTDE MA-A2C** | **0.9235 ± 0.0104** | **0.9268** | **0.8900 ± 0.0185** | **0.8558 ± 0.0155** | **38.9% ± 8.4%** | **87%** |
| **Fraud** | MA-BDQN (DQN) | 0.7723 ± 0.0904 | 0.8004 | 0.6708 ± 0.1542 | 0.5074 ± 0.0828 | 87.8% ± 1.9% | 0% (over-pruned) |
| **Healthcare** | Static Baseline | 0.4762 | 0.5793 | 0.0756 | 0.2204 | 0.0% | — |
| **Healthcare** | **CTDE MAPPO** | **0.5337 ± 0.0025** | **0.5769** | **0.2830 ± 0.0051** | 0.2101 ± 0.0026 | **46.0% ± 5.6%** | **80%** |
| **Healthcare** | **CTDE MA-A2C** | **0.5335 ± 0.0022** | **0.5775** | **0.2827 ± 0.0047** | 0.2107 ± 0.0035 | **46.0% ± 5.4%** | **87%** |
| **Healthcare** | MA-BDQN (DQN) | 0.5288 ± 0.0027 | 0.5667 | 0.3010 ± 0.0171 | 0.1882 ± 0.0144 | 92.8% ± 2.3% | 0% (over-pruned) |
| **Network** | Static Baseline | 0.5208 | 0.5165 | 0.2883 | 0.0029 | 0.0% | — |
| **Network** | **CTDE MAPPO** | **0.8308 ± 0.0042** | **0.8340** | **0.8078 ± 0.0150** | **0.6187 ± 0.0963** | **36.2% ± 4.3%** | **87%** |
| **Network** | **CTDE MA-A2C** | **0.8401 ± 0.0120** | **0.8296** | **0.8248 ± 0.0145** | **0.6641 ± 0.0887** | **37.3% ± 6.1%** | **87%** |
| **Network** | MA-BDQN (DQN) | 0.6702 ± 0.0324 | 0.7081 | 0.6590 ± 0.1869 | 0.3446 ± 0.1482 | 89.8% ± 2.9% | 0% (over-pruned) |

*Full multi-seed tables, ablation study (`Static` vs `FS-Only` vs `DA-Only` vs `Joint`), real-data XGBoost cross-check, convergence curves, and 4-method XAI panels are archived in `results/final_benchmark/` and compiled in `submission/`.*

## Quick Start

```bash
# 1. Setup virtual environment and install all unified dependencies
python -m venv .venv
.venv\Scripts\activate               # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
pip install -e .

# 2. Verify all 87+ unit & integration tests across all 6 team modules
pytest

# 3. Run the one-command working live demonstration (2 agents, 3 RL algos, 4 XAI methods)
python scripts/run_demo.py

# 4. Open the self-contained interactive visual dashboard in any browser
#    -> results/final_benchmark/interactive_demo.html
#    (Optional Streamlit dashboard: `pip install streamlit && streamlit run app/streamlit_demo.py`)

# 5. Re-run the complete real-data benchmark & regenerate all Phase 1/2/3 PDF reports
python scripts/fetch_data.py
python -m baselines prepare --strict
python -m baselines run --strict
python -m baselines verify
python scripts/run_full_benchmark.py --updates 8 --episodes 3 --horizon 6 --seeds 42 43 44 --workers 3
python scripts/build_interactive_dashboard.py
python scripts/build_submission_reports.py
```

## Repository & Submission Layout

```text
configs/baselines.yaml             seeds, split ratios, preprocessing, model configs
src/baselines/                     curated splits, leak-free preprocessor, static LightGBM/XGBoost baselines
src/joint_fsda_env/                JointFSDAEnv PettingZoo ParallelEnv, composite reward, KS distortion
feature/agent1-fs/                 Agent 1 (pi_FS) actor, redundancy analyzer, subspace projection
feature/agent2-da/                 Agent 2 (pi_DA) policy, masked action space, SMOTE/ADASYN/Noise executor
feature/xai-shap/                  4-method XAI: TreeSHAP (online/offline), LIME, Integrated Gradients, Counterfactuals/Rules
feature/marl-ppo/                  IntegratedEnv, CTDE MAPPO, CTDE MA-A2C, Multi-Agent Branching Double DQN
scripts/
  fetch_data.py                    real benchmark dataset download & validation
  run_demo.py                      one-command working demonstration
  run_full_benchmark.py            full 3-dataset x 3-RL-algo x 3-seed + XGBoost + 4-method XAI runner
  build_interactive_dashboard.py   generates results/final_benchmark/interactive_demo.html
  build_submission_reports.py      generates submission/Phase 1, Phase 2, Phase 3 MD & PDF reports
app/streamlit_demo.py              optional Streamlit interactive dashboard
results/final_benchmark/           verified CSVs, training curves, plots, XAI panels, interactive_demo.html
submission/                        ready-to-upload 3-folder Google Drive package (Phase 1, Phase 2, Phase 3)
docs/                              BASELINES.md, INTERFACE_CONTRACT.md, mdp_diagrams.md
```
