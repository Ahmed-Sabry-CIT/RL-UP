# LightGBM full-run review (seed 42)

Source: full_results.zip supplied by Ziad Mostafa. All metrics below are fractions unless stated otherwise. The original results are retained unchanged.

## Training diagnostics

| Dataset | Mode | Steps | PPO updates | Mean reward | Max validation F1 | Mean feature reduction | Steps with synthesis | Critic MSE first | Critic MSE last |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| network | da_only | 283 | 10 | -0.2303 | 0.9285 | 0.0000 | 0.9717 | 1.0581 | 0.6899 |
| network | fs_only | 162 | 10 | -0.0807 | 0.6840 | 0.5072 | 0.0000 | 0.1338 | 0.0589 |
| network | joint | 306 | 10 | -0.0336 | 0.9210 | 0.5260 | 0.9739 | 0.1175 | 0.0792 |
| healthcare | da_only | 291 | 10 | -0.6342 | 0.5240 | 0.0000 | 0.7010 | 6.3370 | 3.4521 |
| healthcare | fs_only | 290 | 10 | -0.2060 | 0.4788 | 0.5138 | 0.0000 | 0.5472 | 0.3175 |
| healthcare | joint | 285 | 10 | -0.3499 | 0.5305 | 0.5139 | 0.6982 | 1.5818 | 0.5217 |
| fraud | da_only | 292 | 10 | -0.1095 | 0.9156 | 0.0000 | 0.9658 | 0.2869 | 0.3383 |
| fraud | fs_only | 306 | 10 | 0.1136 | 0.8364 | 0.4928 | 0.0000 | 0.1173 | 0.0744 |
| fraud | joint | 318 | 10 | 0.1129 | 0.9175 | 0.5117 | 0.9686 | 0.0827 | 0.0738 |

All logged numerical metrics are finite (2,533 transitions and 90 updates). No forced feature repair was logged. The first-to-last joint critic MSE decreases on all datasets; this is not proof of policy convergence or cross-seed stability.

The original evaluator uses a single deterministic episode and permits the reset baseline to win. The training logs use sampled actions and contain higher validation scores, but do not record masks/actions or historical classifier checkpoints, so their best rows cannot be reported as test results or reconstructed exactly.

## Additional evaluation protocol

Use evaluate_checkpoints.py to load the final actor weights and compare one deterministic plus eight sampled episodes per trained mode, with the same episode budget and predeclared ranking (validation Macro-F1, G-Mean, fewer features). Early termination can change actual candidate counts. Select only on validation and exclude reset from the trained modes; evaluate each selected candidate on test once. This is a policy-guided validation search, not a single deterministic deployment result. The old test results were already inspected, so the follow-up is exploratory, not an untouched confirmatory test. No guarantee of improvement.

The full runs used one seed and LightGBM only. XGBoost real-data runs, independent seeds, and comparison with the original tuned static baselines remain outstanding. Binary rarest-class-vs-rest results cannot be directly compared with multiclass baseline metrics. Large synthesis counts and noise fallback warrant analysis; no reward modification is made here.

Smoke test: the new evaluator completed on the supplied synthetic demo checkpoints using one deterministic and one stochastic episode. The real checkpoint re-evaluation was subsequently completed on all three datasets; see REEVALUATION_RESULTS.md and the archived candidate logs.
