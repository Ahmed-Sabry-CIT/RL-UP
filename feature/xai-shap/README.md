# XAI Integration & Diagnostics (`feature/xai-shap`)

**Owner:** Ziad Khaled Mahran Asran Ahmed (ID: `931230123`)  
**Role:** XAI Integration & Diagnostics Lead  
**Project:** Idea #4 — Explainability-Guided Multi-Agent Reinforcement Learning (CTDE) for Imbalanced Tabular Learning

## Delivered Scope

1. **Online TreeSHAP Extractors (`src/xai_shap/online.py`)**:
   - `TreeSHAPImportanceProvider`: Plugs into `JointFSDAEnv(importance_provider=...)` to supply global mean `|SHAP|` vectors for **Agent 1 (`π_FS`)**.
   - `LocalMisclassifiedSHAPExtractor`: Computes local TreeSHAP attributions on **misclassified validation samples** (prioritizing minority-class errors) to guide **Agent 2 (`π_DA`)**.
   - `DualRoleXAIExtractor`: Clean wrapper exposing both signals.
2. **Feature & Sample Indexing Alignment (`src/xai_shap/alignment.py`)**:
   - Verified mapping between masked subspaces `[0, mask.sum())` and full feature space `[0, F)` plus stable `row_id` tracking.
3. **Baselines & Environment Bridge (`src/xai_shap/bridges.py`)**:
   - Loads Saeed's `data/processed/<dataset>/` splits, sanity-checks Global SHAP against `results/*.json["top_features"]`, and adapts binary/multiclass splits to `JointFSDAEnv`.
4. **Offline Audit Visualization (`src/xai_shap/offline.py`, `scripts/run_xai_diagnostics.py`)**:
   - Pre- and post-optimization SHAP Summary (Beeswarm) plots, SHAP Dependence plots, Side-by-side **Decision Boundary Audit**, and a verified JSON audit report.
5. **UML 2.5 Diagrams (`docs/diagrams.md`)**:
   - Sequence Diagram, Package/Component Diagram, Dual-Role XAI Signal Routing Diagram, and Decision Boundary Audit Template.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

pytest -v
python scripts/run_xai_diagnostics.py --output-dir results
```

## Layout

```text
xai_shap/
├── src/xai_shap/
│   ├── alignment.py        # Mask <-> full-space & row_id alignment
│   ├── bridges.py          # Saeed baselines <-> Ahmed JointFSDAEnv bridge
│   ├── online.py           # Global (pi_FS) & Local Error (pi_DA) TreeSHAP
│   └── offline.py          # Beeswarm, Dependence, Decision Boundary Audit
├── scripts/
│   └── run_xai_diagnostics.py
├── tests/
│   └── test_xai_shap.py
└── docs/
    ├── XAI_SHAP.md         # Documentation & Interface Contract
    └── diagrams.md         # 4 assigned UML 2.5 Diagrams (Mermaid.js)
```
