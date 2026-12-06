# Agent 2 — Adaptive Data Augmentation (`feature/agent2-da`)

**Owner:** Joseph Wafik Edward Labib (ID: `931230093`)  
**Role:** Agent 2: Data Augmentation (`π_DA`) Developer  
**Project:** Idea #4 — Joint Feature Selection and Adaptive Data Augmentation (CTDE MARL)

## Package Layout

```text
agent2_da/
├── notebooks/
│   └── Agent_2_Data_Augmentation_FIXED_EXECUTED.ipynb  # Original executed notebook
├── src/agent2_da/
│   ├── __init__.py          # Public exports
│   ├── config.py            # Agent2Config
│   ├── utils.py             # Seeding and input/validation checks
│   ├── action_space.py      # DAActionSpace (encode, decode, valid_action_mask)
│   ├── mapper.py            # MinoritySubClusterMapper (KMeans, density, entropy, error rate, SHAP)
│   ├── state_builder.py     # DAStateBuilder (fixed-size state vector)
│   ├── executor.py          # DataAugmentationExecutor (SMOTE, ADASYN, Noise + fallback)
│   └── agent.py             # DAPolicyNetwork (PyTorch) & PDAgent
├── scripts/
│   └── run_demo.py          # End-to-end demo, all-action sweep & plots
├── tests/
│   └── test_agent2.py       # 12 core checks + edge-case tests
└── results/
    └── cluster_diagnostics.png
```

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_agent2.py
python scripts/run_demo.py
```
