# XAI Integration & Diagnostics — Interface Contract & Documentation

**Component:** `feature/xai-shap` · **Owner:** Ziad Khaled Mahran Asran Ahmed (ID: `931230123`)  
**Role:** XAI Integration & Diagnostics Lead

---

## 1. Architecture Overview

This module integrates **TreeSHAP** as an active optimization signal inside the MARL loop, cleanly separated from offline audit plotting:

| Module | Responsibility | Primary Consumer |
|---|---|---|
| `xai_shap.online` | `TreeSHAPImportanceProvider` (Global mean `|SHAP|`), `LocalMisclassifiedSHAPExtractor` (Local SHAP on misclassified validation samples), `DualRoleXAIExtractor` | `JointFSDAEnv`, Agent 1 (`π_FS`), Agent 2 (`π_DA`), CTDE PPO |
| `xai_shap.alignment` | Mask validation, subspace-to-full-space (`k ↔ F`) expansion, and stable `row_id` alignment | Online & Offline modules |
| `xai_shap.bridges` | Loads Saeed's frozen `baselines` splits (`arrays.npz`, `schema.json`, `row_id`), checks Top-K rank agreement vs `results/*.json`, adapts binary splits for `JointFSDAEnv` | Upstream (`baselines`) → Downstream (`JointFSDAEnv`) |
| `xai_shap.offline` | Pre/Post SHAP Summary (Beeswarm) plots, Dependence plots, Side-by-side Decision Boundary Audit, JSON audit log | Final evaluation & team review |

---

## 2. Interface Contracts

### 2.1 Upstream — Saeed (`feature/baselines`)
```python
from xai_shap import load_baselines_bundle, sanity_check_against_baseline_top_features, prepare_binary_env_data

bundle = load_baselines_bundle(
    "baselines/data/processed/fraud",
    result_json="baselines/results/fraud__lightgbm.json",
)
X_tr, y_tr, X_va, y_va = prepare_binary_env_data(
    bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
)
```

### 2.2 Environment Hook — Ahmed (`JointFSDAEnv`, `feature/env-mdp`)
Plugs directly into `Env-mdp/Docs/INTERFACE_CONTRACT.md`:
```python
from joint_fsda_env import JointFSDAEnv
from xai_shap import DualRoleXAIExtractor

xai = DualRoleXAIExtractor(max_global_samples=512, max_misclassified=256, seed=42)
env = JointFSDAEnv(X_tr, y_tr, X_va, y_va, importance_provider=xai.importance_provider)
```
- `xai.importance_provider(clf, X_sub, y, mask)` returns a finite, non-negative 1-D `ndarray` of length `mask.sum()`.
- `JointFSDAEnv` scatters it into `imp[mask]` and normalizes it into `obs["fs_agent"]` for **Shehab (`π_FS`)**.

### 2.3 Local Error Signal — Joseph (`π_DA`) & Ziad Mostafa (`CTDE PPO`)
```python
local_res = xai.extract_local_errors(
    clf, X_val[:, mask], y_val, mask, threshold=bundle.threshold, row_ids=bundle.val_row_ids
)
# local_res.local_shap_full          -> float32 (M, F), pruned features == 0.0
# local_res.mean_abs_error_shap_full -> float32 (F,), normalized error profile
# local_res.sample_positions         -> int64 (M,), positions in X_val
# local_res.sample_row_ids           -> int64 (M,), aligned with Saeed's row_id
```

---

## 3. Feature & Sample Indexing Alignment

- Active feature positions `np.flatnonzero(mask)` map projected subspace columns `[0, k)` back to the frozen full feature schema `[0, F)` with pruned features set strictly to `0.0`.
- `validate_alignment(X_sub, mask, shap_sub)` asserts exact shapes and finiteness before signals enter agent observations.
- `align_sample_indices(positions, row_ids)` preserves immutable `row_id` tracking across splits.
