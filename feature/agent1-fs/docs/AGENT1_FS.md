# Agent 1 — Feature Selection (`π_FS`): Interface Contract & Verification

**Component:** `feature/agent1-fs` · **Owner:** Shehab Hossam El-Din Helmy Mohamed (ID: `931230153`)
**Role:** Agent 1 — Feature Selection (`π_FS`) Developer · **Deadline:** December 7, 2026
**Upstream:** Saeed's `feature/baselines` (splits, metrics) · **Environment:** Ahmed's
`JointFSDAEnv` (`docs/INTERFACE_CONTRACT.md`) · **Signals:** Ziad Khaled's
`feature/xai-shap` · **Downstream:** Joseph's `π_DA`, Ziad Mostafa's CTDE PPO.

---

## 1. Schedule coverage

| Scheduled subtask | Where it lives |
|---|---|
| Days 4-5 — compute feature correlation redundancy matrices, wire global SHAP importance vectors into state observations | `redundancy.py` (`safe_correlation_matrix`, `redundancy_scores`, `redundancy_groups`, `RedundancyAnalyzer`), `state.py` (`FeatureObservationBuilder`, `ImportanceWiring`, `resolve_importance_provider`) |
| Days 6-7 — implement the `π_FS` policy network and the binary feature-mask pruning/activation action space | `policy.py` (`FeatureSelectionActor`, `HeuristicFeaturePolicy`), `actions.py` (`FeatureMaskActionSpace`) |
| Day 8 — test lower-dimensional subspace projection, debug mask/action dimensions with the environment | `subspace.py` (`SubspaceProjection`), `tests/test_agent1_fs.py` (integration tests against `JointFSDAEnv`) |
| Day 9 — four assigned diagrams | `docs/diagrams.md` |
| Deliverable — tested code, in-code documentation, verified logs/plots | 23 tests, `results/agent1_fs_report.json`, `results/feature_selection_trace.csv`, `results/pi_fs_selection.png`, `results/run.log` |

---

## 2. Frozen interface (must not change)

| Item | Value | Enforced by |
|---|---|---|
| `fs_agent` observation | `Box[0,1]`, `3F + 4` = `[mask(F), importance(F), redundancy(F), t/T, macro-F1, G-Mean, k/F]` | `fs_observation_dim`, `FeatureObservationBuilder.validate` |
| `fs_agent` action | `MultiBinary(F)`, `1 = keep`, `0 = prune` | `FeatureMaskActionSpace` |
| Empty mask | environment forces the most-important feature (`forced_feature`) | mirrored in `repair` |
| Redundancy block | `ρ_f = Σ_{g≠f} |corr(f,g)| / (F−1)`, static on `X_train` | `redundancy_scores` (matches `env.redundancy` to `<1e-6`) |
| Importance hook | `provider(clf, X_sub, y, mask) -> ndarray[mask.sum()]`, non-negative | `ImportanceWiring` |

**Step order (unchanged):** `π_FS` mask → `π_DA` synthesis inside `X[:, mask]` →
classifier refit → validation-only metrics → shared reward.

---

## 3. Redundancy: matrix, score, groups, pruning audit

```python
from agent1_fs import RedundancyAnalyzer

analyzer = RedundancyAnalyzer(threshold=0.9, feature_names=names).fit(X_train)
analyzer.score_vector          # (F,) float32 -> obs[2F:3F], identical to env.redundancy
analyzer.groups()              # [[1,5,9],[0,8],[2,10],[3,11]]
analyzer.pruning_candidates(importance)   # [1,3,8,9,10]
```

- `|corr|` matrix is computed from the centred Gram matrix with a zeroed diagonal
  (constant columns are treated as uncorrelated instead of producing `NaN`), which
  reproduces `np.corrcoef` exactly while staying finite for degenerate columns.
- Groups are the connected components of `|corr| ≥ τ` (union-find), sorted by size.
  Inside a group the member with the largest global importance is kept; the rest
  become *prunable candidates* — the pruning audit behind diagrams §3.
- The matrix is static per episode by contract: the agent changes the **mask**,
  never the redundancy prior.

## 4. State wiring (global SHAP → observation)

```python
from agent1_fs import ImportanceWiring, resolve_importance_provider, FeatureObservationBuilder

wiring = ImportanceWiring(resolve_importance_provider("auto"))   # TreeSHAP, else gain
env = JointFSDAEnv(X_tr, y_tr, X_va, y_va, importance_provider=wiring.subvector)

builder = FeatureObservationBuilder(env.redundancy)
obs = builder.build(mask, importance_sub, t=env.t, horizon=env.T,
                    macro_f1=env.last["macro_f1"], gmean=env.last["gmean"])
builder.decode(obs)     # mask / importance / redundancy / scalars
```

- `resolve_importance_provider("auto")` returns Ziad Khaled's
  `TreeSHAPImportanceProvider` when `feature/xai-shap` + `shap` are importable, and
  otherwise a gain-importance fallback (`importance_type="gain"`, then
  `|corr(feature, label)|`). `ImportanceWiring.backend` reports which one is active
  (`"tree_shap"` / `"gain_fallback"`).
- In-repo integration needs no install: `feature/xai-shap/src/xai_shap.py` is a
  single module with relative imports, so the wiring registers its `src` folder as
  a synthetic package and loads `alignment` + `online` — the same technique that
  component's own tests use. This avoids modifying Ziad Khaled's files.
- `ImportanceWiring` enforces length `mask.sum()`, finiteness and non-negativity,
  normalises to sum 1, scatters back to width `F` (zeros on pruned features) and
  caches `last_full` for diagnostics. A provider that returns the wrong shape
  raises immediately rather than silently misaligning the observation.
- `FeatureObservationBuilder.build` reproduces the environment's `fs_agent`
  vector to `1e-6` (test `test_builder_reproduces_environment_observation`), so
  offline policy development needs no environment step.

## 5. Action space (`FeatureMaskActionSpace`)

| Method | Behaviour |
|---|---|
| `from_logits(z)` / `from_probs(p)` | `p ≥ threshold` (default 0.5), then budget enforcement |
| `repair(mask, scores)` | any mask → valid mask; empty becomes the highest-scoring feature |
| `top_k(scores, k)` | deterministic "keep the best `k`" (heuristic policy) |
| `sample_near(mask, flip_prob)` | temporal exploration: flip each bit with probability `flip_prob` |
| `delta(prev, cur)` | activated / pruned indices, `n_selected`, `feature_reduction` |
| `contains(action)` | shape + binary + `min_features ≤ Σ ≤ max_features` |

`min_features`/`max_features`/`core_features` are agent-side guards only: the
environment still sees a plain `MultiBinary(F)` action, so the frozen contract is
untouched. Budget repair is what makes the state machine's `Masked-Out` state
reachable (diagrams §1).

## 6. Subspace projection & dimension debugging

```python
proj = agent.projection                 # SubspaceProjection(agent.mask)
X_sub = proj.project(X_train)           # (N, F) -> (N, k), original column order
proj.expand_matrix(X_sub)               # (N, k) -> (N, F), zeros on pruned
proj.expand_vector(shap_sub)            # (k,)   -> (F,), zeros on pruned
proj.report(X_train, importance)        # reduction, retained variance/importance, names
```

Dimension checks (all raise `ValueError`, verified in tests):

| Boundary | Contract |
|---|---|
| observation | `obs.size == 3F + 4`, `F` recovered by `n_features_from_observation` |
| action | `mask.size == F`; `env.action_space(FS).contains(mask)` |
| projection | `X_sub.shape[1] == mask.sum()`; `expand_*` restores width `F` |
| agent vs env | `FeatureSelectionAgent(F)` rejects observations implying another `F` |
| importance | provider output length `== mask.sum()` (wiring), `F` or `mask.sum()` (builder) |

## 7. Policy network and training

```
per-feature encoder   [mask_f, importance_f, redundancy_f] --3→h→d--> (B,F,d)
global context        [t/T, F1, G-Mean, k/F]               --4→d------> (B,1,d)
shared trunk          ReLU(Linear(d→d)) on embedding + context
action head           Linear(d→1) per feature                      -> (B,F) logits
structured bias       + softplus(g_imp)·F·(imp−mean imp) − softplus(g_red)·(ρ−mean ρ)
action                p = sigmoid(logit); threshold/sample -> valid MultiBinary(F)
```

Defaults `h=64`, `d=32` → 4 353 parameters, independent of `F`. Both priors are
**centred** so they reorder features without shifting the overall keep-rate; the
head bias is initialised at `logit(0.6)` to start inside the 30-60 % reduction
target. Full tensor-shape diagram: `docs/diagrams.md` §4.

- `FeatureSelectionActor` reshapes the planar observation slice `[mask(F), importance(F), redundancy(F)]` from `(B, 3F)` via `reshape(B, 3, F).transpose(1, 2)` into `(B, F, 3)`.
- `actor.step(obs, space)` → `PolicyStep(mask, log_prob, entropy)` where `log_prob` is scored on the actually executed (repaired) mask so PPO ratios match `evaluate_actions(obs, masks)`.
- `actor.evaluate_actions(obs, masks)` and `actor.ppo_loss(...)` are the hooks for
  Ziad Mostafa's PPO (clipped surrogate + entropy; no critic inside `π_FS`).
- `training.train_reinforce(env, actor, episodes=...)` is the single-agent warm
  start used by the demo script; it is seeded (`torch.manual_seed`) and
  reproducible mask-for-mask across runs.

## 8. Verified results — real benchmarks (seed 0)

Data and command:

```bash
python scripts/fetch_data.py                           # UCI/OpenML/NSL-KDD -> data/raw (~150 MB)
PYTHONPATH=src python -m baselines prepare             # Saeed's stratified splits
cd feature/agent1-fs
python scripts/run_agent1_fs.py --data ../../data/processed/fraud \
    --importance shap --train --episodes 8 --horizon 5 --out results/fraud
```

Global importance is real TreeSHAP mean |SHAP| (Ziad Khaled's provider), the
classifier is LightGBM, and `π_DA` is held at Agent 2's placeholder
(`method=smote, ratio=0.5`). `--min-keep-fraction 0.4 --max-keep-fraction 0.7`
enforces the project's 30-60 % reduction target, so no result can collapse to a
handful of columns.

### fraud — F = 30, 170 883 train rows, 295 minority (0.17 %)

| Setting | Features kept | Reduction | Macro-F1 | G-Mean | PR-AUC | Retained SHAP |
|---|---|---|---|---|---|---|
| Full features, no augmentation | 30 | 0 % | 0.5546 | 0.6777 | 0.2461 | 100 % |
| Full features + SMOTE placeholder | 30 | 0 % | 0.8872 | 0.8644 | 0.7496 | 100 % |
| Heuristic `π_FS` + SMOTE | 18 | 40 % | 0.8921 | 0.8468 | **0.7586** | 85.4 % |
| Learned `π_FS` actor + SMOTE | 12 | 60 % | **0.8987** | 0.8586 | 0.7325 | **86.8 %** |

### network (NSL-KDD `KDDTrain+` local split, rare class as minority) — F = 59, 75 583 train rows, 31 minority

*(Note: local `data/processed/network/arrays.npz` was generated from `KDDTrain+.txt` while keeping Saeed's frozen `data/processed/*/schema.json` untouched in git.)*

| Setting | Features kept | Reduction | Macro-F1 | G-Mean | PR-AUC | Retained SHAP |
|---|---|---|---|---|---|---|
| Full features, no augmentation | 59 | 0 % | 0.6815 | **0.8524** | 0.2099 | 100 % |
| Full features + SMOTE placeholder | 59 | 0 % | **0.8043** | 0.7976 | **0.6482** | 100 % |
| Heuristic `π_FS` + SMOTE | 35 | 41 % | 0.7306 | 0.7384 | 0.4402 | 99.2 % |
| Learned `π_FS` actor + SMOTE | 24 | 59 % | 0.7082 | 0.6741 | 0.4127 | **99.3 %** |

### healthcare (readmission, rarest class as minority) — F = 92, 61 059 train rows, 6 814 minority

| Setting | Features kept | Reduction | Macro-F1 | G-Mean | PR-AUC | Retained SHAP |
|---|---|---|---|---|---|---|
| Full features, no augmentation | 92 | 0 % | **0.4752** | **0.0696** | **0.2116** | 100 % |
| Full features + SMOTE placeholder | 92 | 0 % | 0.4704 | 0.0000 | 0.1909 | 100 % |
| Heuristic `π_FS` + SMOTE | 55 | 40 % | 0.4722 | 0.0420 | 0.1882 | **95.5 %** |
| Learned `π_FS` actor + SMOTE | 37 | 60 % | 0.4735 | 0.0555 | 0.1842 | 91.7 % |

**What these numbers say (honestly):**

- On fraud, the learned `π_FS` actor improves Macro-F1 to **0.8987** (beating both full features + SMOTE at 0.8872 and the heuristic at 0.8921) while cutting 60 % of the columns (12/30) and retaining **86.8 %** of the baseline SHAP mass.
- On network, both `π_FS` policies retain >99 % of the baseline SHAP mass (99.2 % heuristic at 35/59 features; 99.3 % actor at 24/59 features). Pruning still trades ~7–10 Macro-F1 points relative to full features + SMOTE (0.7306 / 0.7082 vs. 0.8043) because the rarest class has only 31 training rows, so dropping low-SHAP columns still removes edge-case support for that tiny minority pocket.
- On healthcare, the learned actor retains **91.7 %** of the baseline SHAP mass at 60 % reduction (37/92) and slightly edges out both heuristic (0.4735 vs. 0.4722) and full + SMOTE (0.4704), yet all variants sit near Macro-F1 ≈ 0.47 and G-Mean < 0.07 because the frozen environment classifies at a fixed threshold of 0.5 on a class with ~11 % prevalence. The bottleneck is the threshold/metric contract, not `π_FS`; it needs threshold tuning in the MARL/evaluation component.
- Redundancy (τ = 0.9): 0 groups on fraud (|corr| < 0.9 between distinct columns), 3 on network, 19 on healthcare — so the redundancy prior is doing real work on network/healthcare and almost none on fraud.
- The learned actor (6–8 REINFORCE episodes, single agent) consistently preserves high-SHAP features across all domains (86.8–99.3 % retained SHAP) and beats the heuristic on fraud, healthcare, and demo; it is a warm start, not a converged CTDE policy.

### demo smoke test (synthetic, no download)

`python scripts/run_agent1_fs.py --data demo --importance shap --train --episodes 8 --horizon 5 --seed 0 --out results`
on `make_demo_data` (F = 20, 845/115 train rows): full `0.5395 / 0.3163 / 0.2563`, full + DA `0.6159 / 0.5328 / 0.2655`, heuristic `12/20 (40 %) 0.5283 / 0.3552 / 0.3085` (76.6 % retained SHAP), actor `10/20 (50 %) 0.5902 / 0.4723 / 0.2527` (68.4 % retained SHAP — top 10 SHAP features kept). Redundancy recovered the planted duplicate groups `[1,5,9] [0,8] [2,10] [3,11]`.

Artefacts per run: `results/<dataset>/agent1_fs_report.json` (dimensions,
redundancy groups, full-feature + DA-only + both `π_FS` rollouts, deltas),
`feature_selection_trace.csv` (per-step mask/metrics trace for the selected policy),
`pi_fs_selection.png` (training curve + selected-vs-importance bars), and
`run.log` (the captured stdout log, or `results/run.log` for demo).

## 9. Tests

```text
23 passed                     # feature/agent1-fs/tests/test_agent1_fs.py
```

Coverage: redundancy matches `env.redundancy`; planted duplicate groups;
pruning-candidate selection; observation builder byte-compatible with the
environment; importance wiring validation/normalisation and real TreeSHAP
integration with `JointFSDAEnv`; mask budget/empty repair and `core_features`
respecting `max_features`; logit masking + deltas; subspace round-trip and
shape errors; heuristic and torch policies; actor channel-layout & permutation
equivariance; `step()`/`evaluate_actions()` log-prob consistency and RNG
reproducibility; `FeatureSelectionAgent.reset()` determinism; agent action-dict
compatibility with `env.step`; full episode rollouts; torch gradients and
`ppo_loss`; REINFORCE smoke test.

## 10. Integration notes for the team

- **Ziad Mostafa (CTDE PPO):** keep `FeatureSelectionActor` as the decentralised
  actor; call `evaluate_actions`/`ppo_loss` with the shared advantage. The
  centralised critic sees `env.state()` (`3F+3K+8`), which is outside this module.
- **Joseph (`π_DA`):** `agent.mask` / `SubspaceProjection` define the handshake
  subspace; `expand_matrix`/`expand_vector` restore full width for diagnostics.
- **Ziad Khaled (XAI):** install `feature/xai-shap` (or `pip install shap`) and
  pass `ImportanceWiring(TreeSHAPImportanceProvider(...))`; no code change needed.
- **Ahmed (env):** no environment change is required. The agent only uses the
  frozen `fs_agent` observation/action and the `importance_provider` hook.

## 11. Edge cases handled

- All-zero mask (policy or adversarial) → repaired to the most important feature,
  matching the environment's `forced_feature`.
- Over-budget mask → top-`max_features` by score; under-budget → highest-scoring
  inactive features.
- Constant/degenerate feature columns → zero correlation, no `NaN` propagation.
- Provider returning a wrong-length or non-finite vector → immediate `ValueError`.
- Observation from a different `F` → `ValueError` before the actor runs.
- Feature reduction can never reach 0 columns (`min_features ≥ 1`) or prune a
  `core_feature`.

## 12. Limitations

- The REINFORCE warm start is single-agent and short (6-8 episodes): it holds
  `π_DA` at a fixed SMOTE action and optimises the shared reward, so it is a
  sanity baseline for the actor, not the final CTDE result. On network it
  retains 99.3 % of SHAP mass at 59 % reduction while losing Macro-F1 relative
  to full features + SMOTE due to the tiny (31-row) minority class.
- The shared reward mixes two effects: the reference rows "full + SMOTE" vs
  "full features" show that most of the fraud/network metric lift comes from the
  DA placeholder, not from feature selection. Integrated runs with Joseph's real
  `π_DA` are needed before claiming a joint benefit.
- Healthcare's fixed 0.5 decision threshold keeps G-Mean near zero regardless of
  the feature subset; threshold tuning belongs to the evaluation component.
- `scripts/run_agent1_fs.py` loads `arrays.npz` from Saeed's processed split; it
  does not re-run the baseline models, so the full-feature reference uses the
  environment's classifier settings (LightGBM, 60 trees) rather than the tuned
  baseline configuration.
- TreeSHAP is exercised through `feature/xai-shap`'s provider (`importance_backend
  = "tree_shap"`), loaded from the in-repo checkout. If a teammate installs it as
  a package, `feature/agent1-fs` also needs `shap>=0.45` + `lightgbm>=4.3`; without
  them the run silently falls back to gain importance and records that in the
  report.
