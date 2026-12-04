# Agent 1 (`π_FS`) — Assigned UML & Technical Diagrams

**Owner:** Shehab Hossam El-Din Helmy Mohamed (ID: `931230153`)
**Component:** `feature/agent1-fs` · Diagrams in Mermaid.js (UML 2.5)

This document covers the four diagrams assigned to Agent 1 in Section 3 of the
task distribution:

1. UML State Machine Diagram — feature states across episode steps
2. UML Class Diagram — `π_FS` actor network
3. Subspace Projection & Redundancy Pruning Diagram
4. Neural Network Architecture Diagram (with tensor shapes)

---

## 1. UML State Machine Diagram — feature states

Every feature `f ∈ [0, F)` is an independent state machine per episode. The mask
is `MultiBinary(F)`, so the state machine's alphabet is the per-feature bit,
not a global "explore/exploit" mode. The environment also guarantees a repair
path: an all-zero action forces the most important feature back to `Active`
(`forced_feature`), and the agent-side action space repairs empty/over-budget
masks before they reach the environment.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Active : env.reset()<br/>mask_f = 1 (rollback)

    state Active {
        [*] --> Contributing
        Contributing --> Contributing : a_FS,f = 1<br/>keep / re-activate
        Contributing --> Redundant : ρ_f ↑ and SHAP_f ↓<br/>(structured bias)
    }

    state Pruned {
        [*] --> Inactive
        Inactive --> Inactive : a_FS,f = 0<br/>stays out of the subspace
    }

    state MaskedOut {
        [*] --> Transient
        Transient --> Transient : budget enforcement<br/>max_features exceeded
    }

    Active --> Pruned : a_FS,f = 0<br/>[f not in core_features]
    Pruned --> Active : a_FS,f = 1 or min_features repair<br/>or forced_feature
    Active --> MaskedOut : budget cap<br/>[Σ mask > max_features, rank outside top-max]
    MaskedOut --> Pruned : end of action projection
    MaskedOut --> Active : re-selected next step
    Active --> [*] : episode terminates / truncates (T steps or patience)
    Pruned --> [*] : episode terminates / truncates (T steps or patience)
    MaskedOut --> [*] : episode terminates / truncates

    note right of Active
        Observable in obs_FS[0:F] as mask_f = 1.
        Importance and redundancy blocks stay width F
        (pruned entries keep their static redundancy,
        importance is re-estimated on the subspace).
    end note

    note right of Pruned
        Subspace column removed: X_sub = X[:, mask].
        π_DA synthesises only inside this subspace and
        TreeSHAP attributions return to full width with 0.
    end note

    note right of MaskedOut
        Purely agent-side constraint state (budget repair).
        The environment never sees a mask wider than
        [min_features, max_features].
    end note
```

**Transition guards (implemented in `FeatureMaskActionSpace`)**

| Transition | Guard | Code |
|---|---|---|
| `Pruned → Active` | `sigmoid(logit_f) ≥ threshold` **or** `Σ mask < min_features` repair | `from_probs`, `_enforce_budget` |
| `Active → Pruned` | `sigmoid(logit_f) < threshold` | `from_probs` |
| `Active → MaskedOut` | `Σ mask > max_features`, rank outside top-`max_features` | `_enforce_budget` |
| `MaskedOut → Pruned` | end of action projection (dropped to satisfy `max_features`) | `_enforce_budget` |
| any → `Active` | `f ∈ core_features` (locked on first) | `_enforce_budget`, `top_k` |
| `∅ → Active` | empty mask, forced most-important feature | `repair` / env `forced_feature` |

---

## 2. UML Class Diagram — `π_FS` actor network

```mermaid
classDiagram
    class FeatureSelectionActor {
        <<nn.Module>>
        +int hidden
        +int feature_dim
        -Sequential feature_encoder
        -Sequential context_encoder
        -Sequential trunk
        -Linear action_head
        -Parameter importance_gain
        -Parameter redundancy_gain
        +forward(obs) Tensor
        +distribution(obs) Bernoulli
        +act(obs, space, explore, rng) ndarray
        +step(obs, space, explore, rng) PolicyStep
        +evaluate_actions(obs, masks) dict
        +ppo_loss(obs, masks, old_log_prob, advantages) tuple~Tensor, dict~
    }

    class HeuristicFeaturePolicy {
        <<reference baseline>>
        +float keep_fraction
        +float redundancy_weight
        +scores(obs) ndarray
        +logits(obs) ndarray
        +act(obs, space, explore, rng) ndarray
        +step(obs, space, explore, rng) PolicyStep
    }

    class FeatureSelectionAgent {
        +int n_features
        +tuple feature_names
        +FeatureMaskActionSpace space
        +ndarray mask
        +int t
        +act(obs, explore) ndarray
        +env_action(obs, explore, da_action) dict
        +observe(obs, mask, info) StepRecord
        +reset(seed)
        +projection() SubspaceProjection
    }

    class FeatureMaskActionSpace {
        +int n_features
        +int min_features
        +int max_features
        +tuple core_features
        +float threshold
        +repair(mask, scores) ndarray
        +from_probs(probs, threshold, scores) ndarray
        +from_logits(logits, threshold, scores) ndarray
        +top_k(scores, k) ndarray
        +sample(rng) ndarray
        +sample_near(mask, flip_prob, rng, scores) ndarray
        +delta(previous, current) MaskDelta
        +contains(action) bool
    }

    class FeatureObservationBuilder {
        +ndarray redundancy
        +int dim
        +build(mask, importance, t, horizon, macro_f1, gmean) ndarray
        +decode(obs) FeatureObservation
        +validate(obs)
    }

    class ImportanceWiring {
        +callable provider
        +bool normalize
        +ndarray last_full
        +__call__(clf, X_sub, y, mask) ndarray
        +subvector(clf, X_sub, y, mask) ndarray
    }

    class RedundancyAnalyzer {
        +float threshold
        +ndarray corr_
        +ndarray scores_
        +list groups_
        +fit(X) RedundancyAnalyzer
        +score_vector() ndarray
        +groups(mask) list
        +pruning_candidates(importance, mask, threshold) list
        +describe(top_k) dict
    }

    class SubspaceProjection {
        +ndarray mask
        +tuple feature_names
        +int n_selected
        +indices() ndarray
        +project(X) ndarray
        +expand_matrix(X_sub) ndarray
        +expand_vector(values) ndarray
        +retained_importance(importance) float
        +retained_variance(X) float
        +report(X, importance) dict
        +validate(X, values)
    }

    FeatureSelectionAgent o-- FeatureSelectionActor : policy
    FeatureSelectionAgent o-- HeuristicFeaturePolicy : fallback policy
    FeatureSelectionAgent o-- FeatureMaskActionSpace : constrained action space
    FeatureSelectionAgent ..> SubspaceProjection : exposes
    FeatureSelectionAgent ..> FeatureObservationBuilder : builds/validates obs
    FeatureSelectionActor ..> FeatureObservationBuilder : consumes 3F+4 layout
    FeatureSelectionActor ..> FeatureMaskActionSpace : projects logits -> mask
    ImportanceWiring ..> FeatureObservationBuilder : global SHAP block
    RedundancyAnalyzer ..> FeatureObservationBuilder : static redundancy block
```

**Design notes**

- The encoder is **feature-wise** (`3 → h → d` applied to `[mask_f, imp_f, red_f]`),
  so parameter count is independent of `F`; the pairwise correlation matrix enters
  the actor through its row-mean redundancy block plus the structured bias, keeping
  the input at the frozen `3F+4` width.
- `importance_gain` / `redundancy_gain` are `softplus`-constrained parameters, so
  the SHAP/redundancy prior can only *help* or *hurt* keep-probabilities, never
  flip the sign of its own interpretation. They are learned by PPO/REINFORCE.
- `act`/`step` always project through `FeatureMaskActionSpace`, so the policy
  cannot emit an empty or over-budget mask; `ppo_loss` consumes the same
  log-probs, keeping the PPO ratio consistent with the executed mask.

---

## 3. Subspace Projection & Redundancy Pruning Diagram

```mermaid
flowchart TD
    A["X_train (N × F)<br/>finite, scaled, split upstream"] --> B["safe_correlation_matrix<br/>|Pearson| , diag = 0"]
    B --> C["redundancy_f = Σ_{g≠f} |corr_fg| / (F−1)<br/>→ obs_FS[2F:3F]"]
    B --> D{"|corr_fg| ≥ τ ?<br/>τ = 0.9"}
    D -- yes --> E["redundancy group {f, g, …}<br/>union-find"]
    D -- no --> F["independent feature"]
    E --> G["keep the group member with<br/>max global SHAP importance"]
    G --> H["prunable candidates<br/>(redundancy.py::pruning_candidates)"]

    I["π_FS actor<br/>logits_F = head(embed(mask, SHAP, ρ))<br/>+ g_imp·F·(SHAP − mean SHAP)<br/>− g_red·(ρ − mean ρ)"] --> J["sigmoid(logits) ≥ 0.5"]
    J --> K["mask ∈ {0,1}^F<br/>budget repair: 1 ≤ Σm ≤ F"]
    H -. prior / diagnostics .-> I
    K --> L["SubspaceProjection.project<br/>X_sub = X[:, mask]  (N × k)"]
    L --> M["downstream classifier<br/>LightGBM / XGBoost on X_sub"]
    L --> N["π_DA augments inside X_sub<br/>(SMOTE / ADASYN / noise)"]
    M --> O["Macro-F1, G-Mean, PR-AUC on X_val"]
    O --> P["shared reward R_t<br/>− γ·(k/F) feature cost"]
    O --> Q["TreeSHAP on subspace<br/>→ importance (F), zeros on pruned"]
    Q --> C2["next obs_FS<br/>(mask, importance, ρ, t/T, F1, G-Mean, k/F)"]
    C2 --> I
    P --> I

    subgraph PRUNE["what pruning does to sample neighbourhoods"]
        direction LR
        R1["full space F=20<br/>copies 8:12 duplicate 0:4<br/>distances dominated by noise"] --> R2["projected space k=10<br/>duplicate columns removed<br/>minority sub-clusters separate"]
    end
    L -.-> PRUNE
```

**Reading the diagram.** The redundancy matrix has two jobs: it is a *state
feature* (row-mean per feature) and an *offline pruning audit* (groups +
`pruning_candidates`). It is never mutated by the agent — the mask changes, the
correlation prior does not, which is exactly the environment's frozen contract
(`JointFSDAEnv.redundancy` is computed once on `X_train`).

`SubspaceProjection.expand_matrix`/`expand_vector` are the inverse maps back to
width `F` with `0` on pruned columns, so TreeSHAP vectors and the classifier's
importances stay aligned with the frozen feature schema.

---

## 4. Neural Network Architecture Diagram

Tensor shapes annotated on every transition, as required by the project's
annotation standard. `B` = batch, `F` = features, `h = hidden`, `d = feature_dim`.

```mermaid
flowchart LR
    OBS["obs_FS<br/>[mask, importance, redundancy, scalars]"] -->|"obs_FS: (B, 3F+4) float32"| SPLIT["planar split"]
    SPLIT -->|"planar slice: (B, 3F)"| RESHAPE["reshape(B, 3, F)<br/>transpose(1, 2)"]
    RESHAPE -->|"(B, F, 3) [mask, imp, ρ]"| FEAT["per-feature block"]
    SPLIT -->|"(B, 4) [t/T, F1, G-Mean, k/F]"| CTX["scalar context block"]

    FEAT -->|"(B, F, 3)"| FE1["Linear(3 → h)"] -->|"(B, F, h)"| R1["ReLU"] -->|"(B, F, h)"| FE2["Linear(h → d)"] -->|"(B, F, d)"| R2["ReLU"]
    CTX -->|"(B, 4)"| CE1["Linear(4 → d)"] -->|"(B, d)"| R3["ReLU"] -->|"(B, d)"| UNSQ["unsqueeze(1)"]

    R2 -->|"(B, F, d)"| ADD["broadcast add"]
    UNSQ -->|"(B, 1, d)"| ADD
    ADD -->|"(B, F, d)"| TR1["Linear(d → d)"] -->|"(B, F, d)"| TR2["ReLU"] -->|"(B, F, d)"| HEAD["Linear(d → 1)"] -->|"(B, F, 1)"| SQ["squeeze(-1)"]

    SQ -->|"(B, F) raw logits"| BIAS["structured bias<br/>+ softplus(g_imp)·F·(imp − μ_imp)<br/>− softplus(g_red)·(ρ − μ_ρ)"] -->|"(B, F) logits"| SIG["sigmoid"] -->|"(B, F) probs ∈ (0,1)"| BIN["p ≥ 0.5 / Bernoulli sample"] -->|"(B, F) ∈ {0,1}"| REP["FeatureMaskActionSpace.repair<br/>1 ≤ Σ ≤ max_features, cores locked"] -->|"(F,) int8"| ACT["MultiBinary(F) → fs_agent"]
```

| Stage | Operation | Output shape | Parameters |
|---|---|---|---|
| feature encoder | `Linear(3, h) → ReLU → Linear(h, d) → ReLU` | `(B, F, d)` | `3h + h + hd + d` |
| context encoder | `Linear(4, d) → ReLU` | `(B, d)` | `4d + d` |
| shared trunk | `Linear(d, d) → ReLU` | `(B, F, d)` | `d² + d` |
| action head | `Linear(d, 1)` | `(B, F)` | `d + 1` |
| structured bias | `softplus(g_imp)`, `softplus(g_red)` | `(B, F)` | `2` |

Defaults: `h = 64`, `d = 32` → 4 353 parameters, independent of `F`
(`3·64 + 64 + 64·32 + 32 + 4·32 + 32 + 32·32 + 32 + 32 + 1 + 2`).

**Losses (shared with the MARL lead's PPO):**

```
ratio_t   = exp(log π_θ(a_t | o_t) − log π_θ_old(a_t | o_t))
L_policy  = −E[ min( ratio_t · Â_t , clip(ratio_t, 1−ε, 1+ε) · Â_t ) ]
L_total   = L_policy − c_ent · H[π_θ(·|o_t)]
```

The critic is deliberately **outside** this module: `π_FS` is a decentralised
actor, the centralised critic `V(s_t)` lives in the CTDE integration.
