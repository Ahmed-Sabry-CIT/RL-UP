# Checkpoint re-evaluation — LightGBM, seed 42

Source: terminal output supplied by Ziad Mostafa on 14 December 2026; initial comparisons from `results/full/*/comparison.csv` (uploaded archive). This summary transcribes observed results; it is not a new training run. The re-evaluation uses one deterministic and eight stochastic episodes per trained mode, ranks candidates on validation Macro-F1 (then G-Mean and feature count), and evaluates selected candidates on the test split. The test split had already been inspected in the initial run; these are exploratory results, not an independent confirmatory evaluation.

## Test results

| Dataset | Mode | Macro-F1 | G-Mean | PR-AUC (AP) | Features | Reduction | Synthetic rows | Validation Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Network | Static | 0.5523 | 0.4470 | 0.0271 | 59 | 0.00% | 0 | 0.6815 |
| Network | FS-only | 0.8199 | 0.8943 | 0.5395 | 32 | 45.76% | 0 | 0.7067 |
| Network | DA-only | 0.9000 | 0.8944 | 0.8417 | 59 | 0.00% | 7,525 | 0.9285 |
| Network | Joint MARL | 0.8529 | 0.7746 | 0.7161 | 31 | 47.46% | 7,525 | 0.9210 |
| Healthcare | Static | 0.4762 | 0.0756 | 0.2204 | 92 | 0.00% | 0 | 0.4752 |
| Healthcare | FS-only | 0.4770 | 0.0812 | 0.2193 | 35 | 61.96% | 0 | 0.4775 |
| Healthcare | DA-only | 0.5361 | 0.2899 | 0.2055 | 92 | 0.00% | 47,431 | 0.5256 |
| Healthcare | Joint MARL | 0.5349 | 0.2876 | 0.2066 | 45 | 51.09% | 47,431 | 0.5260 |
| Fraud | Static | 0.5614 | 0.7103 | 0.2660 | 30 | 0.00% | 0 | 0.5546 |
| Fraud | FS-only | 0.7963 | 0.7951 | 0.4532 | 19 | 36.67% | 0 | 0.8201 |
| Fraud | DA-only | 0.9215 | 0.8921 | 0.8617 | 30 | 0.00% | 16,764 | 0.9146 |
| Fraud | Joint MARL | 0.9323 | 0.9035 | 0.8758 | 16 | 46.67% | 170,293 | 0.9087 |

## Interpretation

- All three selected joint configurations fall within the 30–60% feature-reduction target.
- Network: joint improves substantially over the matched unaugmented static reference, but DA-only achieves higher classification metrics; joint uses 31 rather than 59 features with the same synthetic count.
- Healthcare: joint improves Macro-F1 and G-Mean over static, but AP decreases (0.2204 to 0.2066). DA-only has slightly better F1 and G-Mean. Minority detection remains weak.
- Fraud: joint has the highest observed test F1, G-Mean and AP while retaining 16/30 features. DA-only has higher validation F1 (0.9146 vs 0.9087), and joint uses 170,293 synthetic rows vs 16,764 for DA-only (~10.2x). The synthetic count closes the full training imbalance gap, so minimal synthetic overhead is not demonstrated.
- The trade-off plots show only nondominated points among four observed configurations on two axes (test F1 and feature reduction); they do not establish a global Pareto frontier or include synthetic cost as an objective.

## Initial vs expanded evaluation (joint, test Macro-F1)

| Dataset | Initial | Expanded | Change (percentage points) |
|---|---:|---:|---:|
| Network | 55.23% | 85.29% | +30.06 |
| Healthcare | 47.57% | 53.49% | +5.92 |
| Fraud | 84.20% | 93.23% | +9.03 |

## Limitations

Single training seed, LightGBM real-data results only; independent repeated training, uncertainty intervals, and real-data XGBoost comparisons remain outstanding. Healthcare and Network use rarest-class vs rest rather than multiclass. The static comparator is an unaugmented all-feature classifier at threshold 0.5, not the original team baseline with different tuning and tasks. Repeated validation search can overfit validation, and the tiny Network target class makes metrics especially sensitive. Synthetic interpolation on encoded categorical columns may generate unrealistic values. Report candidate selection, not average policy performance. Keep original results and the actual re-evaluation output (candidate CSV, selected actions, evaluation config and figures). The summary CSV was originally transcribed from the terminal log. The archived evaluation outputs are now available in `results/reevaluation/`; the selected feature counts and validation ranking were cross-checked against the candidate logs (554 candidates across three datasets).

Figures: `../results/summary/` (four ablation charts and three observed trade-off charts).

## Actual augmentation in selected joint configurations

| Dataset | Requested method | Actual method | Synthetic rows |
|---|---|---|---:|
| Network | Noise | Noise | 7,525 |
| Healthcare | SMOTE | SMOTE | 47,431 |
| Fraud | ADASYN | Noise fallback | 170,293 |

Source: `results/reevaluation/*/selected_actions.json`. A failed oversampling request can trigger the integration adapter's Gaussian noise fallback. The archived record does not contain the exact exception, so the cause of the selected Fraud fallback cannot be established. Do not label this result successful ADASYN.
