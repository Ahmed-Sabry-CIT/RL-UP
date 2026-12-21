# Submission Package — Google Drive 3-Folder Structure

This directory mirrors the exact three-folder Google Drive submission structure required by *Reinforcement Learning (RL) Project – Phase 2 & 3 Submission*:

```text
submission/
├── Phase 1/
│   ├── Phase1_Project_Description.pdf    # Strictly 3 pages (Page 1: Title + 6 Team Members & IDs; Pages 2-3: Problem, Objectives, RL, MAS & XAI)
│   └── Phase1_Project_Description.md     # Editable Markdown source
├── Phase 2/
│   ├── Phase2_Implementation_Report.pdf  # Full Phase 2 report covering all 7 required sections + architecture + results + XAI examples
│   ├── Phase2_Implementation_Report.md   # Editable Markdown source
│   └── interactive_demo.html             # Self-contained browser demo (zero dependencies)
└── Phase 3/
    ├── Phase3_Final_Report.pdf           # Complete Final Report with 3-seed RL comparisons, ablations, XGBoost cross-check, and 4-method XAI audits
    ├── Phase3_Final_Report.md            # Editable Markdown source
    ├── benchmark_summary_aggregated.csv  # Multi-seed mean +/- std benchmark table
    ├── benchmark_summary_raw.csv         # Per-run raw evaluation table
    └── interactive_demo.html             # Self-contained interactive visual dashboard
```

## Mapping to the Grading Criteria (10/10 + Bonus)

| Phase | Grading Criterion | Marks | Delivered Evidence |
|---|---|---:|---|
| **Phase 1** | Problem statement, objectives & expected outcomes, role of RL, role of MAS & XAI | **2.0** | `Phase 1/Phase1_Project_Description.pdf` (exact 3-page format, all 6 names & IDs) |
| **Phase 2** | MAS: >=2 agents, roles/responsibilities, interaction & decision-making | **1.5** | `src/joint_fsda_env/env.py`, `feature/agent1-fs/`, `feature/agent2-da/`, `feature/marl-ppo/src/integration.py` |
| **Phase 2** | RL Techniques: 1st & 2nd RL algorithms | **1.0** | `feature/marl-ppo/src/algorithms.py` (**3 RL algorithms**: CTDE MAPPO, CTDE MA-A2C, MA-BDQN) |
| **Phase 2** | Evaluation & XAI: >=2 evaluation methods with results | **0.5** | `scripts/run_full_benchmark.py`, `results/final_benchmark/` (6 evaluation methods) |
| **Phase 3** | Final System Completion & Integration of all components | **1.25** | Unified repo passing `87+` pytest tests & `97/97` baseline verify checks + `scripts/run_demo.py` |
| **Phase 3** | MAS: Correct implementation of both agents & interaction | **0.5** | PettingZoo `parallel_api_test` + sequential subspace handshake verified on 3 real domains |
| **Phase 3** | RL Algorithms: Both RL algorithms + Comparison & Analysis | **1.0** | 3-seed head-to-head comparison & convergence analysis of MAPPO vs MA-A2C vs MA-BDQN |
| **Phase 3** | Experimental Evaluation: >=2 evaluation methods + Results analysis | **1.0** | Macro-F1, G-Mean, PR-AUC (0.5 & tuned), Feature Reduction, Cumulative Reward, Loss, Success Rate, Episode Length, Runtime & Inference Speedup across LightGBM & XGBoost |
| **Phase 3** | Explainable AI: >=2 XAI methods + Explanation of actual agent decisions | **1.0** | **4 implemented XAI methods**: TreeSHAP (online + real pre/post audits), LIME, Integrated Gradients Saliency, Counterfactuals + Rule-Based Surrogate Trees explaining actual `pi_FS` & `pi_DA` decisions |
| **Phase 3** | Final Deliverables: Complete final report & organized source code | **0.25** | `Phase 3/Phase3_Final_Report.pdf`, updated root `README.md`, clean modular packages |
| **Bonus** | Going above and beyond | **Bonus** | 3 distinct RL families (PPO + Actor-Critic + Branching Double DQN), 4 XAI methods, 3 massive real-world benchmarks x 2 tree classifiers x 3 seeds, interactive HTML + Streamlit dashboard (`app/streamlit_demo.py`) |
