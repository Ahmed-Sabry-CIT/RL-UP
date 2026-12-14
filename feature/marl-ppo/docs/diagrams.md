# CTDE architecture and training diagrams

## 1. Deployment / system architecture (logical single-process CPU deployment)
```mermaid
flowchart TB
  subgraph Runtime[Python process - decentralized actor execution]
    FS[FS actor: 3F+4 to F logits]
    DA[DA actor: 3K+4 to A logits]
    ENV[JointFSDAEnv]
    TREE[LightGBM or XGBoost]
    SHAP[Global and local TreeSHAP]
    FS -->|mask F| ENV
    DA -->|method ratio cluster| ENV
    ENV --> TREE --> SHAP --> ENV
    ENV -->|local FS observation| FS
    ENV -->|local DA observation| DA
  end
  subgraph Training[Training only]
    C[Central critic: 3F+3K+8 to 128 to 64 to 1]
    B[Rollout buffer]
    PPO[GAE and clipped PPO]
    C --> B --> PPO
    PPO --> C
  end
  ENV -->|global state| C
  ENV -->|reward and transitions| B
  FS -->|raw action and log probability| B
  DA -->|action ID and log probability| B
  PPO --> FS
  PPO --> DA
```

## 2. Communication / timing (sequence notation)
```mermaid
sequenceDiagram
  participant T as Trainer
  participant F as FS actor
  participant D as DA actor
  participant E as Environment
  participant C as Critic
  participant B as Buffer
  T->>E: reset
  loop Episode steps
    T->>F: local observation
    T->>D: local observation
    F-->>T: raw mask, log probability
    D-->>T: action ID, log probability
    T->>C: global state
    C-->>T: value
    T->>E: joint action
    Note over E: FS projection, DA synthesis, fit, SHAP, reward
    E-->>T: next observations, reward, done
    T->>C: next global state
    T->>B: store transition and values
  end
  T->>B: compute GAE after rollout batch
  loop PPO epochs
    T->>F: clipped policy update
    T->>D: clipped policy update
    T->>C: value regression
  end
```

## 3. Rollout and information sharing
```mermaid
flowchart LR
  O1[FS local obs B x 3F+4] --> A1[FS actor]
  O2[DA local obs B x 3K+4] --> A2[DA actor]
  O1 --> S[Concatenate global state]
  O2 --> S
  S --> V[Critic B x 1]
  A1 --> R[Rollout records]
  A2 --> R
  V --> R
  R --> G[Shared reward and GAE]
  G --> P[Training updates only]
```

## 4. Empirical figures
`results/demo/ablation.png` and `pareto.png` are generated from held-out demo scores, not invented points. For each benchmark rerun the same script. Pareto plot uses Macro-F1 and feature reduction; the ablation plot also includes G-Mean and PR-AUC. These are observed configurations, not an exhaustive Pareto frontier.

Mermaid source is editable. These are logical architecture and sequence/flow diagrams, not certified UML 2.5 deployment or communication diagrams.

## 5. Additional UML source

Editable PlantUML files: [deployment](uml/ctde_deployment.puml), [communication](uml/ctde_communication.puml), [timing](uml/ctde_timing.puml). Timing is schematic, not measured execution duration. These sources supplement the Mermaid diagrams; rendering and formal UML 2.5 conformance have not been independently validated. Real empirical figures are in `results/summary/`.
