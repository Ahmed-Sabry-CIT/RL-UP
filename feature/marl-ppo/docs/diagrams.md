# CTDE architecture and training diagrams

Static PNG previews are used below so GitHub can display the diagrams without a Mermaid renderer. SVG files and editable Mermaid sources are linked under each figure.

## 1. Deployment / system architecture (logical single-process CPU deployment)
![Ctde Architecture](images/ctde_architecture.png)

[SVG version](images/ctde_architecture.svg) | [Editable Mermaid source](mermaid/ctde_architecture.mmd)


## 2. Communication / timing (sequence notation)
![Ctde Communication](images/ctde_communication.png)

[SVG version](images/ctde_communication.svg) | [Editable Mermaid source](mermaid/ctde_communication.mmd)


## 3. Rollout and information sharing
![Ctde Rollout](images/ctde_rollout.png)

[SVG version](images/ctde_rollout.svg) | [Editable Mermaid source](mermaid/ctde_rollout.mmd)


## 4. Empirical figures
`results/demo/ablation.png` and `pareto.png` are generated from held-out demo scores, not invented points. For each benchmark rerun the same script. Pareto plot uses Macro-F1 and feature reduction; the ablation plot also includes G-Mean and PR-AUC. These are observed configurations, not an exhaustive Pareto frontier.

Real-data exploratory re-evaluation figures: [Macro-F1 ablation](../results/summary/ablation_macro_f1.png), [G-Mean](../results/summary/ablation_gmean.png), [PR-AUC](../results/summary/ablation_pr_auc.png), [feature reduction](../results/summary/ablation_feature_reduction.png), and Pareto plots for [Fraud](../results/summary/pareto_fraud.png), [Healthcare](../results/summary/pareto_healthcare.png), and [Network](../results/summary/pareto_network.png).

Mermaid source is editable. These are logical architecture and sequence/flow diagrams, not certified UML 2.5 deployment or communication diagrams.

## 5. Additional UML source

Editable PlantUML files: [deployment](uml/ctde_deployment.puml), [communication](uml/ctde_communication.puml), [timing](uml/ctde_timing.puml). Timing is schematic, not measured execution duration. These sources supplement the Mermaid diagrams; rendering and formal UML 2.5 conformance have not been independently validated. Real empirical figures are in `results/summary/`.
