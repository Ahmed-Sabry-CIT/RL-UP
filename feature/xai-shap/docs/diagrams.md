# Ziad Khaled — Assigned UML 2.5 & Technical Diagrams (Mermaid.js)

**Component:** `feature/xai-shap` · **Owner:** Ziad Khaled Mahran Asran Ahmed (ID: `931230123`)  
**Role:** XAI Integration & Diagnostics Lead  
**Standard:** UML 2.5 (Mermaid.js)

---

## 1. UML 2.5 Sequence Diagram — Real-Time TreeSHAP Extraction Flow

Real-time call flow between the downstream tree classifier (`LightGBM`/`XGBoost`), `shap.TreeExplainer`, alignment validation, and the state observation builders inside the MARL loop.

```mermaid
sequenceDiagram
    autonumber
    participant Env as JointFSDAEnv (State Builder)
    participant Clf as Tree Classifier<br/>(LightGBM / XGBoost)
    participant Global as TreeSHAPImportanceProvider
    participant Local as LocalMisclassifiedSHAPExtractor
    participant SHAP as shap.TreeExplainer
    participant Align as alignment<br/>(Mask & row_id)
    participant FS as pi_FS Obs Builder
    participant DA as pi_DA Obs Builder

    Env->>+Clf: fit(X_train[:, mask] ∪ synth, y_aug)
    Clf-->>-Env: fitted model
    Env->>+Clf: predict_proba(X_val[:, mask])
    Clf-->>-Env: pred, proba (validation metrics)

    rect rgb(235, 245, 255)
        Note over Env,FS: Global XAI Signal (guides Agent 1 pi_FS)
        Env->>+Global: __call__(clf, X_sub [N, k], y_train, mask [F])
        Global->>Global: _stratified_subsample(max=512)
        Global->>+SHAP: shap_values(X_eval [<=512, k])
        SHAP-->>-Global: raw SHAP -> normalized [N', k]
        Global->>+Align: validate_alignment(X_eval, mask, shap_mat)
        Align-->>-Global: verified [N', k] & full_importance [F]
        Global-->>-Env: mean(|SHAP|) vector [k = mask.sum()]
        Env->>Env: scatter into imp[mask] & L1-normalize [F]
        Env->>FS: obs_FS [3F+4] = [mask, global_SHAP, redundancy, metrics]
    end

    rect rgb(255, 243, 235)
        Note over Env,DA: Local Error XAI Signal (guides Agent 2 pi_DA)
        Env->>+Local: extract(clf, X_val[:, mask], y_val, mask, row_ids)
        Local->>Local: filter misclassified {i : y_hat_i != y_i} (prioritize minority)
        alt n_misclassified > 0
            Local->>+SHAP: shap_values(X_miss [M, k])
            SHAP-->>-Local: signed local SHAP [M, k]
            Local->>+Align: expand_subspace_matrix & align_sample_indices(row_ids)
            Align-->>-Local: local_shap_full [M, F], sample_row_ids [M]
        else n_misclassified == 0
            Local->>Local: return empty [0, F] & zero mean_abs_error_shap [F]
        end
        Local-->>-DA: LocalMisclassifiedSHAPResult ([M, F], [F], row_ids)
    end
```

---

## 2. UML 2.5 Package / Component Diagram — Online Extractors vs. Offline Audit Scripts

Clear architectural separation between low-latency **online state-signal extractors** (used inside the RL loop) and **offline audit visualization scripts** (used post-training for diagnostics).

```mermaid
flowchart TB
    subgraph PKG_UP["<<package>> Upstream Contracts"]
        BASE["<<component>> baselines (Saeed)<br/>arrays.npz, schema.json, val.parquet (row_id),<br/>LightGBM/XGBoost baselines, results/*.json"]
        ENV["<<component>> joint_fsda_env (Ahmed)<br/>JointFSDAEnv(ParallelEnv), mask [F]"]
    end

    subgraph PKG_XAI["<<package>> xai_shap (feature/xai-shap)"]
        subgraph COMP_BRIDGE["<<component>> bridges.py"]
            BR1["load_baselines_bundle()"]
            BR2["sanity_check_against_baseline_top_features()"]
            BR3["prepare_binary_env_data()"]
        end

        subgraph COMP_ALIGN["<<component>> alignment.py"]
            AL1["validate_mask / active_feature_indices"]
            AL2["expand_subspace_vector / expand_subspace_matrix"]
            AL3["align_sample_indices (row_id) / validate_alignment"]
        end

        subgraph COMP_ONLINE["<<component>> online.py (Online State-Signal Extractors)"]
            IF1(["<<interface>> ImportanceProvider<br/>(clf, X_sub, y, mask) -> [k]"])
            ON1["TreeSHAPImportanceProvider"]
            ON2["LocalMisclassifiedSHAPExtractor"]
            ON3["DualRoleXAIExtractor"]
            IF1 -.->|realizes| ON1
            ON3 --> ON1
            ON3 --> ON2
        end

        subgraph COMP_OFFLINE["<<component>> offline.py + scripts/run_xai_diagnostics.py"]
            OF1["compute_audit_snapshot()"]
            OF2["plot_shap_summary_beeswarm() / plot_shap_dependence()"]
            OF3["plot_decision_boundary_audit() / export_audit_json()"]
            OF1 --> OF2
            OF1 --> OF3
        end
    end

    subgraph PKG_DOWN["<<package>> Downstream Consumers"]
        AG1["<<component>> Agent 1: pi_FS (Shehab)<br/>Consumes global SHAP [F] in obs_FS [3F+4]"]
        AG2["<<component>> Agent 2: pi_DA (Joseph)<br/>Consumes local misclassified SHAP [M, F]"]
        PPO["<<component>> CTDE MARL PPO (Ziad Mostafa)<br/>Integrates DualRoleXAIExtractor"]
        ART["<<artifact>> Offline Diagnostic Outputs<br/>Summary, Dependence, Audit PNGs + JSON"]
    end

    BASE -->|<<flow>> frozen splits, schema, top_features| COMP_BRIDGE
    COMP_BRIDGE -->|<<use>> BaselinesBundle| COMP_OFFLINE
    COMP_BRIDGE -->|<<use>> binary env arrays| ENV
    ENV -->|<<call>> importance_provider hook| IF1

    COMP_ONLINE -.->|<<use>>| COMP_ALIGN
    COMP_OFFLINE -.->|<<use>>| COMP_ALIGN
    COMP_OFFLINE -.->|<<use>> compute_treeshap_matrix| COMP_ONLINE

    ON1 -->|global mean abs SHAP [F]| AG1
    ON2 -->|local error SHAP [M, F]| AG2
    ON3 -->|online XAI module| PPO
    COMP_OFFLINE -->|writes| ART
```

---

## 3. Dual-Role XAI Signal Routing Diagram

Demonstrates that explainability is an **active optimization driver inside the RL loop**: global mean absolute SHAP feeds `π_FS`, while local misclassified-sample SHAP vectors guide `π_DA`.

```mermaid
flowchart LR
    CLF["Downstream Tree Classifier<br/>LightGBM / XGBoost<br/>fitted on X_train[:, m_t] ∪ X_synth<br/>shape: (N_aug, k)"] --> TE["shap.TreeExplainer<br/>Exact TreeSHAP"]

    subgraph GLOBAL_PATH["Role 1: Global Mean Absolute SHAP"]
        direction TB
        G1["Stratified Subsample X_eval<br/>shape: (<=512, k)"]
        G2["Global Mean |SHAP|<br/>φ_global(j) = mean_i |φ_i,j|<br/>shape: (k,) non-negative"]
        G3["Align & Scatter via mask m_t<br/>full_importance: float32 (F,)<br/>pruned features = 0.0"]
        G1 --> G2 --> G3
    end

    subgraph LOCAL_PATH["Role 2: Local Misclassified-Sample SHAP"]
        direction TB
        L1["Filter Misclassified Validation Rows<br/>{i ∈ Val : y_hat_i != y_i}<br/>minority errors prioritized, cap M<=256"]
        L2["Signed Local SHAP Matrix<br/>local_shap_full: float32 (M, F)<br/>aligned with row_id (M,)"]
        L3["Error Feature Profile<br/>mean_abs_error_shap_full: float32 (F,)"]
        L1 --> L2 --> L3
    end

    TE -->|"shap_values (N', k)"| G1
    TE -->|"shap_values (M, k)"| L1

    G3 -->|"Feeds obs_FS (3F+4)"| PFS["Agent 1: pi_FS (Feature Selection)<br/>Prunes noisy & redundant features"]
    L3 -->|"Guides targeted augmentation"| PDA["Agent 2: pi_DA (Data Augmentation)<br/>Targets misclassified minority regions"]

    PFS -->|"Projected subspace m_{t+1}"| NEXT["Next RL Step (t + 1)<br/>Retrain & Evaluate on Validation"]
    PDA -->|"Augmented training fold"| NEXT
```

---

## 4. Decision Boundary Audit Template (Pre- vs. Post-Optimization)

Side-by-side layout generated by `plot_decision_boundary_audit(...)` comparing Pre-optimization (Static Baseline) vs. Post-optimization (MARL Joint FS+DA) SHAP summary/beeswarm plots.

```mermaid
flowchart TB
    TITLE["Decision Boundary Audit: Pre- vs. Post-MARL Optimization (TreeSHAP)<br/>Output: results/decision_boundary_audit.png (15.0 × 6.8 in, 160 DPI, Matplotlib)"]

    subgraph AUDIT_GRID["Side-by-Side Beeswarm Comparison + Shared Colorbar"]
        direction LR
        subgraph LEFT["Left Panel: Pre-Optimization (Static Baseline)"]
            direction TB
            LM["Header Badge<br/>Features: F / F (0.0% pruned)<br/>Macro-F1 | G-Mean | PR-AUC"]
            LB["SHAP Summary Beeswarm (Top-K Features)<br/>• Noisy/redundant features dilute splits<br/>• Weak separation around SHAP = 0<br/>• Ranked by global mean |SHAP|"]
            LM --> LB
        end

        subgraph RIGHT["Right Panel: Post-Optimization (Joint MARL FS+DA)"]
            direction TB
            RM["Header Badge<br/>Features: k / F (30%–60% pruned)<br/>Macro-F1 | G-Mean | PR-AUC"]
            RB["SHAP Summary Beeswarm (Top-K Retained Features)<br/>• Pruned features removed (0.0 in full F)<br/>• Sharper SHAP separation on minority class<br/>• Cross-checked with SHAP Dependence plot"]
            RM --> RB
        end

        CB["Shared Colorbar<br/>coolwarm [Low -> High]<br/>Feature value scale"]
    end

    subgraph COMPANION["Companion Offline Diagnostic Plots"]
        direction LR
        D1["shap_summary_pre.png & shap_summary_post.png<br/>Standalone Beeswarm plots"]
        D2["shap_dependence_top.png<br/>Top feature vs. SHAP + auto interaction"]
        D3["xai_audit_report.json<br/>Verified metrics, reduction %, top-k SHAP"]
    end

    TITLE --> AUDIT_GRID --> COMPANION
```
