# Synthetic reproducibility demo

This example is entirely simulated from a fixed random seed and invented distributions. No patient records, hospital exports, individual trajectories, fitted clinical data distributions, real dates, or trained study weights were used to generate it. All identifiers begin with SYN (or Patient/SYN). Cohort names only indicate their role in the workflow; they do not represent the named study hospitals.

The objective is **computational reproducibility**: verify input formats, temporal alignment, feature extraction, patient-grouped training and validation, and generation of evaluation outputs. The performance of any model on these data is arbitrary and must not be interpreted as clinical validation or compared with the manuscript's estimates.

## 1. Quick start

From the repository root, using Python 3.12 (the tested demo environment):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-demo.txt
python demo/run_demo.py
```

The default demo uses regularized logistic regression because it runs on CPU without credentials, model downloads, GPU hardware or access to sensitive data. It directly loads the named helper definitions from the released `training-validation/lr_internal.ipynb` (model pipeline, Optuna objective, grouped out-of-fold predictions, threshold selection, point metrics and patient-cluster bootstrap). It does not execute the notebook's placeholder paths or heavy reporting/SHAP cells. The CLI handles the outer loop, holdout/external evaluation, and output writing. The external evaluation uses the same LR model and threshold-selection helpers as internal evaluation.

By default, the demo uses three outer and three inner folds, one repeat, four Optuna trials per optimization, and 100 bootstrap iterations per threshold rule. These are deliberately reduced settings. The original paper's fuller analysis settings can be configured through the notebook code, or through the CLI options for this demo; this does not make synthetic estimates equivalent to the paper.

## 2. Included data

| Cohort file under `demo/data/` | Encounters | Fictional patients | Fever events |
|---|---:|---:|---:|
| development.csv | 240 | 192 | 114 |
| temporal_holdout.csv | 100 | 80 | 37 |
| external.csv | 160 | 128 | 52 |
| Total | 500 | 400 | 203 |

The tables each contain 51 predictors specified by the original preprocessing notebook, two IDs and a binary outcome. Recurrent stays share a patient identifier within a cohort; IDs do not overlap across cohorts. Different cohort roles and modest shifts are simulated, not fitted to observed institutional characteristics. The chronological holdout is later than the development period.

- `feature_columns.json`: explicit ordered feature allowlist; never infer predictors from all columns.
- `cohort_summary.csv`: counts and outcome frequencies.
- `raw/<cohort>/`: timestamped temperature, vital signs, labs, patient demographics, diagnostic codes, antibiotic administrations and explicit index events, plus a regular 8-hour series for Chronos-2.
- `raw/<cohort>/DEMO_ONLY_elixhauser_reference.xlsx`: invented small lookup fixture, solely for exercising the released comorbidity mapping; **not the official HCUP reference**.
- `data_dictionary.md`: feature and raw-table schemas.

## 3. Regenerate from scratch / exercise preprocessing

```bash
python demo/generate_synthetic_data.py
```

The script generates the raw tables and calls the released functions in `data-processing/preprocessing.py`, in the same order as the published preprocessing notebook: measurement cleanup, time-lag assignment, backward as-of alignment, Fourier features, within-encounter forward filling, lag and temperature summary statistics, comorbidity mapping and static covariates.

The original repository contained a second mid-file `from __future__ import annotations`, which is invalid Python syntax. This package removes that duplicate only; no other existing preprocessing-module code is changed.

Three important distinctions when using the demo:
- The preprocessing implementation anchors its windows to the first temperature observation flagged during antibiotic administration. The simulator places a temperature measurement exactly at the first IV antibiotic (t0) so that both definitions coincide. For real data, check and align the anchor explicitly.
- The released `add_static_covariates` implementation computes `length_stay` using the timing of the first **target-window** observation. The synthetic workflow overrides that column with the known admission-to-antibiotic interval (in days), so it does not depend on target-window information. This is a documented difference from the literal released helper. Confirm the intended definition against the manuscript before using real data.
- The abbreviated comorbidity reference is an artificial test fixture; for clinical data, use the appropriate official HCUP mapping, data governance and coding conventions. Values and units are illustrative only.

The exact time convention in the released preprocessing code is lag_2 = [0,24] h, lag_1 = (24,48] h, target = (48,72] h. Every synthetic encounter has at least one measured temperature >=38 °C in lag_1, and its label is computed from measured temperatures in the target window. Future temperatures are not passed into the predictor table. The simulator has intermittent missing lab draws but does not attempt to reproduce clinical missingness, measurement scheduling, case mix, physiology, or real-world effect sizes.

## 4. Outputs

The demo writes `demo/demo_output/` by default:

- case_predictions.csv — one probability per encounter per CV repeat, plus holdout and external predictions and three binary threshold rules.
- grouped_cv_fold_diagnostics.csv — group separation diagnostics.
- thresholds.csv — thresholds and tuning parameters chosen only from development / outer-training patients.
- metrics_patient_cluster_bootstrap.csv — encounter-level point estimates and patient-clustered percentile intervals for each cohort and threshold rule.
- roc_pr_calibration.png — ROC, precision-recall and reliability curves (first CV repeat).
- run_config.json — run settings and exact feature list.

These bootstrap intervals resample fixed predictions by patient, not the complete model development process. Calibration is assessed with Brier score and reliability plot, not recalibrated in this demo. SHAP, decision-curve analysis, full calibration regression and the manuscript's full model comparison are not part of the lightweight runner. The original notebooks remain available.

## 5. Use your own prepared data

Provide encounter-level CSV files with identical explicit predictors, binary fever outcome, unique encounter IDs and complete patient IDs. Use compatible definitions, timing and units from the manuscript; map local source fields upstream. Example:

```bash
python demo/run_demo.py --development /path/development.csv \
  --holdout /path/holdout.csv --external /path/external.csv \
  --features demo/data/feature_columns.json --output-dir results
```

Keep patients disjoint across the three input cohorts; the runner rejects overlapping IDs and incomplete/nonfinite features. It also checks that both classes are present. This is a conservative demo design; temporal cohorts with repeated patients across time require a separately defined evaluation protocol. Never use target-window observations or outcome-related fields as features. Real data must be handled under the applicable ethical, legal and institutional requirements.

## 6. Full foundation-model demo (TabPFN + Chronos-2)

This is the principal workflow for the npj Digital Medicine study. It runs **real pretrained models**, comparing TabPFN with the 51 structured predictors against TabPFN with an additional Chronos-2-derived feature, on the same encounters and splits. It is not a simulation of model outputs.

### Install

Create a separate environment from the lightweight LR environment. Example for Linux CPU (Python 3.12, the tested environment):

```bash
python -m venv .venv-full
source .venv-full/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo-full.txt
```

For macOS, install the standard platform PyTorch wheel instead of the Linux CPU-specific index; for CUDA, select the appropriate PyTorch wheel for your hardware. Model weights will be downloaded on first use (approximately several hundred MB in total). Internet access or authorized locally cached model weights are required. If a provider requires authentication or licence acceptance, follow its access procedure and use an environment token; do not commit credentials. Local alternatives: `--chronos-model /path/to/authorized/chronos2/model_directory` and `--tabpfn-model-path /path/to/authorized/tabpfn-v2-classifier.ckpt`. No model weights or credentials are bundled.

The original requirements file is retained. The demo uses the actual `tabpfn.TabPFNClassifier` (TabPFN v2, package version 2.0.9) directly rather than the unavailable PyPI pin `tabpfn-extensions==0.1.8`. Chronos is pinned to 2.0.0 as in the repository. The updated versions are a compatible demo environment, not a reconstruction of the manuscript's exact historical environment. Confirm the original model checkpoint/version for strict paper-level replication.

### Run the complete workflow

```bash
python demo/run_full_demo.py
```

Default: 3 outer and 3 inner folds, 1 repeat, 4 ensemble estimators (TabPFN v2 default), 100 bootstrap draws. The model weights are fixed; the classifier is fitted on each training partition, and decision thresholds come from inner grouped OOF predictions. Unlike LR, this TabPFN version does not use Optuna hyperparameter optimization. Both configurations use the same split seed, folds, cases and TabPFN configuration. The final model for each configuration is fitted on the complete development cohort; the holdout and external datasets are not used in training or threshold selection.

A faster CPU smoke test (one TabPFN ensemble member, reduced CV and bootstrap counts):

```bash
python demo/run_full_demo.py --outer-splits 2 --inner-splits 2 \
  --tabpfn-estimators 1 --bootstraps 30 --include-lr
```

For a compatible GPU add `--chronos-device cuda --tabpfn-device cuda`. Both models can run on CPU but execution time depends on hardware; the default run is heavier than this reduced smoke test. `--include-lr` adds the lightweight LR reference; it is not necessary for the primary comparison.

### Generate forecasts separately

```bash
python demo/run_chronos.py
```

- The actual Chronos-2 model receives a regular eight-hour temperature trajectory from admission through exactly t0+48h; no future temperatures or outcome columns enter model inference.
- It predicts +56, +64 and +72 h (point/median forecast plus 0.1, 0.5 and 0.9 quantiles).
- The maximum of the three point forecasts becomes `predictions_max`, matching the aggregation in the released forecasting notebook. The observed future values are joined **after inference**, only for evaluation of temperature forecasting error.
- For portable execution, the loader worker count is set to zero by default instead of the upstream version 2.0.0 hardcoded worker process; this changes loading, not model computations. The script validates every forecast timestamp and encounter ID and writes separate augmented tables and forecast-level outputs. It never replaces failed model inference with a surrogate.
- Chronos-2's version 2.0.0 returns wide prediction/quantile columns; this demo uses that supported schema rather than the original notebook's long-quantile assumption.

The package includes the genuine Chronos-2-generated forecasts in `demo/precomputed_chronos/` (1,500 forecasts, 500 encounter-level rows across the three cohorts). Reuse them without re-running Chronos-2:

```bash
python demo/run_full_demo.py --reuse-forecasts demo/precomputed_chronos
```

You can also run the classifier separately (for example, structured-only):

```bash
python demo/run_demo.py --model tabpfn --device cpu --output-dir results/structured
```

Run it with the three Chronos-augmented CSVs and their extended feature list:

```bash
python demo/run_demo.py --model tabpfn --device cpu \
  --development demo/forecast_output/development.csv \
  --holdout demo/forecast_output/temporal_holdout.csv \
  --external demo/forecast_output/external.csv \
  --features demo/forecast_output/feature_columns.json \
  --output-dir results/hybrid
```

### Full workflow outputs

`demo/full_demo_output/` contains:

- `chronos/`: actual forecasts with quantiles, observed future values (evaluation only), forecasting MAE, model configuration and three augmented encounter tables.
- `tabpfn_structured/`: predictions, thresholds, metrics, fold diagnostics, run configuration and plots for TabPFN without forecast features.
- `tabpfn_chronos/`: equivalent outputs for TabPFN with the maximum predicted temperature.
- `paired_case_predictions.csv` and `paired_comparison.csv`: matched predictions and hybrid-minus-structured differences in AUROC, AUPRC, Brier score and balanced accuracy at training-derived Youden thresholds; paired patient-cluster bootstrap intervals account for recurrent encounters. Positive Brier differences indicate worse performance.
- `logistic_regression/` (optional): LR baseline.

These are simplified demo evaluations, not all manuscript analyses (for example, not SHAP, decision-curve analysis or full calibration regression). No estimate obtained from these invented data is clinically interpretable. The simulation does not guarantee that adding forecasting improves performance.

## 7. Verification and provenance

```bash
python demo/verify_data.py
```

This checks group separation, chronological ordering, the fever eligibility and outcome, the regular forecasting horizon, and invariance of all predictors to perturbations of every post-48-hour measurement in the external fixture. Both the generator and CPU runner were executed successfully. The verification script passed; reference files and an expected-output transcript are included. Software deprecation warnings from the original scikit-learn parameter API may appear under the tested modern environment; they did not prevent successful execution.

The package is based on the public ml-fever-prediction source at commit `e91fc4814c62e2048e848e677e68b224b8e8e0af`. For repository integration, review and add `demo/`, `requirements-demo.txt`, the README changes, and the one-line deduplication of the import in `data-processing/preprocessing.py`. The existing notebooks and original study requirements are otherwise unchanged. The source repository was not modified remotely.

## 8. Verified foundation-model smoke test

The full command with reduced settings from Section 6 was executed successfully on CPU, including the actual pretrained Chronos-2 and TabPFN v2 models plus LR. It generated all 1,500 future temperature forecasts, 500 out-of-sample predictions per classifier configuration, paired comparisons, and three sets of plots. This verifies the actual model workflow, not merely its interface.

The real predicted temperatures are bundled in `precomputed_chronos/`; the reference classifier outputs are in `reference_foundation_output/`, with exact executed settings and model provenance. To verify the bundled files without loading the models:

```bash
python demo/verify_foundation_outputs.py
```

The test checks forecast timestamps, median/point forecasts, maximum feature aggregation, prediction/fold alignment, group separation, and paired differences. The default 3-fold/4-estimator run is more computationally intensive than the tested 2-fold/1-estimator smoke test. Performance will vary with checkpoints, platform and configuration. The actual study's full repeated evaluation is not claimed to have been rerun.
