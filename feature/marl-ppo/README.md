# CTDE PPO integration

Owner: Ziad Mostafa Aly Kamel (931230126)

Run from repository root. This module reuses the existing FS actor, DA policy/action space/executor and TreeSHAP extractors, with Ahmed's environment as the base class.

```bash
pip install -r feature/marl-ppo/requirements.txt
python -m pytest feature/marl-ppo/tests -q
python feature/marl-ppo/scripts/train_marl.py --dataset demo --updates 2 --episodes 2 --horizon 4 --output feature/marl-ppo/results/demo
```

For real data, first follow the root README (`python scripts/fetch_data.py`, `python -m baselines prepare --strict`, with the project installed via `pip install -e .`). The repository excludes the processed arrays.npz files; regenerate them before running real experiments. Run each dataset/model separately, e.g.:

```bash
python feature/marl-ppo/scripts/train_marl.py --dataset fraud --model lightgbm --seed 42 --output feature/marl-ppo/results/fraud_lightgbm_42
```

Repeat for healthcare, network, xgboost, and independent seeds. Real runs can be expensive because each transition refits a tree model. Do not report demo metrics as benchmark results.

## Design decisions
- CTDE: two local actors, one critic over concatenated observations, shared rewards. GAE bootstraps truncations but not true terminations. Bernoulli log probabilities use raw masks before the environment repairs empty masks. DA uses Joseph's discrete action catalog and converts desired class ratio to Ahmed's gap fraction.
- Reward follows the implemented environment (absolute G-Mean, not delta). The augmentation adapter reuses Joseph's oversampling/noise helpers and logs fallback methods. Clusters remain fixed to Ahmed's IDs. Local SHAP error severity is blended equally with DA uncertainty, preserving frozen observation widths; this is an integration design choice, not an original contract requirement.
- Binary rarest-class-vs-rest conversion uses training labels consistently on all splits. Static comparison is a new unaugmented all-feature classifier with identical model and threshold, not the team's tuned multiclass/static SMOTE baseline. Test data is only evaluated after validation-based selection. The fixed threshold is 0.5. Reset baseline is eligible for selection, so a trained policy may yield a no-op final configuration.
- Demo uses train-only standardization, independent held-out test and one seed. Short run verifies execution, not convergence or superiority. Existing teammate modules are unchanged. DA mapper is not reused because its independently computed clusters would conflict with stable environment IDs. DA actor input is the environment observation, rather than Joseph's standalone state-builder output.
- Development smoke tests used the compatibility shim. On the Windows experiment machine, the two MARL tests and twelve upstream environment tests subsequently passed with Gymnasium and PettingZoo installed. Synthetic interpolation on encoded categorical columns is a limitation; categorical validity is not guaranteed.

See `docs/diagrams.md` and `results/demo/` for figures, rollout logs, update losses and checkpoint files.

## Reproduce the reported real-data runs

```bash
python feature/marl-ppo/scripts/train_marl.py --dataset fraud --model lightgbm --seed 42 --updates 10 --episodes 4 --horizon 10 --output feature/marl-ppo/results/new_run/fraud
python feature/marl-ppo/scripts/evaluate_checkpoints.py --checkpoints feature/marl-ppo/results/new_run/fraud --output feature/marl-ppo/results/new_evaluation/fraud --episodes 8
```

Repeat with `network` and `healthcare`. Use fresh output paths to preserve the archived runs. The expanded evaluation samples one deterministic and eight stochastic episodes per trained mode, selects on validation and scores the selected configuration on test.

## Reported results and scope

- [Initial training diagnostics](docs/FULL_RUN_REVIEW.md) and [expanded evaluation results](docs/REEVALUATION_RESULTS.md).
- `results/full/`: real LightGBM training, seed 42; original metrics, logs and actor/critic weights.
- `results/reevaluation/`: real checkpoint evaluation, selected action histories and candidate logs.
- `results/summary/`: aggregate figures and comparison CSV.
- Demo and pilot folders are development evidence, not final benchmark comparisons.
- [Architecture and timing diagrams](docs/diagrams.md), with editable PlantUML deployment and communication/timing sources in `docs/uml/`.

The expanded results are exploratory (the initial test scores were already inspected). All three joint configurations meet the 30–60% feature-reduction target. The real-data XGBoost comparison, independent seeds and an apples-to-apples tuned static baseline remain outstanding. Fraud's selected joint configuration used a Gaussian noise fallback after an ADASYN request, with substantial synthesis overhead.
