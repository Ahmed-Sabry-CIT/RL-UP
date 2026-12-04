# Agent 1 — Feature Selection (`π_FS`) · `feature/agent1-fs`

**Owner:** Shehab Hossam El-Din Helmy Mohamed (ID: `931230153`)
**Deadline:** December 7, 2026
**Project:** Idea #4 — Explainability-Guided Multi-Agent RL (CTDE) for Imbalanced Tabular Learning

## Delivered scope

| Schedule item | Deliverable |
|---|---|
| Days 4-5 · correlation redundancy matrices + global SHAP into state observations | `src/agent1_fs/redundancy.py`, `src/agent1_fs/state.py` |
| Days 6-7 · `π_FS` policy network + binary mask pruning/activation action space | `src/agent1_fs/policy.py`, `src/agent1_fs/actions.py` |
| Day 8 · lower-dimensional subspace projection + mask/action dimension debugging | `src/agent1_fs/subspace.py`, `tests/test_agent1_fs.py` |
| Day 9 · four assigned diagrams | `docs/diagrams.md` |
| Code + docs + verified logs/plots | `docs/AGENT1_FS.md`, `results/agent1_fs_report.json`, `results/feature_selection_trace.csv`, `results/pi_fs_selection.png`, `results/run.log` |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip install -e .
pytest -q

# end-to-end run on the deterministic demo splits (no data download)
python scripts/run_agent1_fs.py --data demo --importance shap --train --episodes 8 --horizon 5 --seed 0 --out results

# on Saeed's curated splits, with TreeSHAP importance and the learned torch actor
cd ../..                                       # repo root
python scripts/fetch_data.py                   # ~150 MB -> data/raw (validated)
PYTHONPATH=src python -m baselines prepare     # stratified splits -> data/processed
cd feature/agent1-fs
python scripts/run_agent1_fs.py --data ../../data/processed/fraud \
    --importance shap --train --episodes 8 --horizon 5 --out results/fraud
```

The demo run prints the frozen dimensions (`obs = 3F+4`, `action = F`), the
redundancy groups, the selected subspace and the resulting Macro-F1 / G-Mean /
PR-AUC, then writes the report, the per-step trace and the selection plot.

## Layout

```text
agent1-fs/
├── src/agent1_fs/
│   ├── redundancy.py    # |corr| matrix, redundancy score, pruning groups/candidates
│   ├── state.py         # 3F+4 observation builder + SHAP/gain importance wiring
│   ├── actions.py       # constrained MultiBinary(F) mask space (empty/budget repair)
│   ├── subspace.py      # project (N,F)->(N,k), expand back, retention diagnostics
│   ├── policy.py        # π_FS torch actor (+ deterministic heuristic reference)
│   ├── agent.py         # env-facing agent, action dict, episode trace
│   └── training.py      # single-agent REINFORCE warm-start for π_FS
├── scripts/run_agent1_fs.py
├── tests/test_agent1_fs.py
├── docs/AGENT1_FS.md    # interface contract, formulas, results
└── docs/diagrams.md     # 4 assigned UML 2.5 diagrams (Mermaid)
```

## Contract in one block

```python
from joint_fsda_env import FS, DA, JointFSDAEnv
from agent1_fs import ImportanceWiring, FeatureSelectionAgent, build_policy

env = JointFSDAEnv(X_tr, y_tr, X_va, y_va, importance_provider=wiring.subvector)
agent = FeatureSelectionAgent(build_policy("torch"), env.F)

obs, _ = env.reset(seed=0)
mask = agent.act(obs[FS])                                  # (F,) in {0,1}
env.step({FS: mask, DA: {"method": 1, "ratio": np.array([0.5]), "cluster": 0}})
```

`obs[FS]` is `[mask(F), global SHAP importance(F), redundancy(F), t/T, macro-F1,
G-Mean, selected-fraction]` — byte-identical to the frozen environment layout.
